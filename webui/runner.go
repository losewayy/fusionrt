package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

type RunnerState struct {
	Phase      string          `json:"phase"`
	Model      *Model          `json:"model,omitempty"`
	Config     *LaunchConfig   `json:"config,omitempty"`
	Health     json.RawMessage `json:"health,omitempty"`
	Error      string          `json:"error,omitempty"`
	Warning    string          `json:"warning,omitempty"`
	CanRestore bool            `json:"canRestore"`
	Revision   uint64          `json:"revision"`
}

type child struct {
	cancel context.CancelFunc
	done   chan struct{}
	err    error
	origin string
}

type launchRecord struct {
	ModelID string       `json:"modelId"`
	Config  LaunchConfig `json:"config"`
}

type Runner struct {
	mu          sync.Mutex
	preflightMu sync.Mutex
	engine      string
	prefsPath   string
	prefs       Preferences
	models      []Model
	state       RunnerState
	worker      *child
	lastGood    *launchRecord
	log         logBuffer
}

func (r *Runner) status() RunnerState {
	r.mu.Lock()
	defer r.mu.Unlock()
	state := r.state
	state.CanRestore = r.lastGood != nil
	return state
}

func (r *Runner) libraries() (Preferences, []Model) {
	r.mu.Lock()
	defer r.mu.Unlock()
	prefs := r.prefs
	prefs.Presets = maps.Clone(prefs.Presets)
	return prefs, slices.Clone(r.models)
}

func (r *Runner) writeCatalog(update func(*Preferences) error) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	next := r.prefs
	next.Directories = slices.Clone(next.Directories)
	next.Files = slices.Clone(next.Files)
	if err := update(&next); err != nil {
		return err
	}
	if err := writePreferences(r.prefsPath, next); err != nil {
		return err
	}
	r.prefs = next
	r.models = catalog(next)
	return nil
}

func (r *Runner) refresh() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.models = catalog(r.prefs)
}

func (r *Runner) model(id string) (Model, error) {
	for _, model := range r.models {
		if model.ID == id {
			return describeModel(model.Path)
		}
	}
	return Model{}, errors.New("model is not in the local library")
}

func launchArgs(model Model, c LaunchConfig, profile string, port int) []string {
	args := []string{
		"serve", "--model", model.Path, "--host", "127.0.0.1", "--port", strconv.Itoa(port),
		"--backend", c.Backend, "--max-seq", strconv.Itoa(c.Context), "--kv-dtype", c.KV, "--slots", strconv.Itoa(c.Slots),
	}
	if profile != "" {
		args = append(args, "--profile", profile)
	}
	if c.Backend == "vulkan" {
		args = append(args, "--vk-device", strconv.Itoa(c.VulkanDevice))
	} else {
		switch c.Fit {
		case "on":
			args = append(args, "--fit")
		case "off":
			args = append(args, "--no-fit")
		}
		switch c.Graph {
		case "on":
			args = append(args, "--graph")
		case "off":
			args = append(args, "--no-graph")
		}
		if c.KVVRAM > 0 {
			args = append(args, "--kv-vram-mb", strconv.Itoa(c.KVVRAM))
		}
		if c.HostKV > 0 {
			args = append(args, "--host-kv-mb", strconv.Itoa(c.HostKV))
		}
	}
	if c.MoEFprof != "" {
		args = append(args, "--moe-fprof", c.MoEFprof)
	}
	switch {
	case c.DFlash2 != "":
		args = append(args, "--dflash2", c.DFlash2, "--adaptive-draft")
	case c.MTP == "on":
		args = append(args, "--spec-mtp", "--draft-tokens", "auto")
	case c.MTP == "off":
		args = append(args, "--no-spec-mtp")
	}
	return args
}

func (r *Runner) command(record launchRecord) ([]string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := record.Config.validate(); err != nil {
		return nil, err
	}
	model, err := r.model(record.ModelID)
	if err != nil {
		return nil, err
	}
	return append([]string{r.engine}, launchArgs(model, record.Config, r.prefs.Profile, 8080)...), nil
}

func (r *Runner) restore() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lastGood == nil {
		return errors.New("there is no successful launch to restore")
	}
	return r.launchLocked(*r.lastGood)
}

func (r *Runner) launch(record launchRecord) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.launchLocked(record)
}

func (r *Runner) launchLocked(record launchRecord) error {
	if r.state.Phase == "loading" {
		return errors.New("cancel the current load before starting another")
	}
	if err := record.Config.validate(); err != nil {
		return err
	}
	model, err := r.model(record.ModelID)
	if err != nil {
		return err
	}
	if path := r.prefs.Profile; path != "" {
		if _, err := os.Stat(path); err != nil {
			return fmt.Errorf("hardware profile: %w", err)
		}
	}
	port, err := workerPort()
	if err != nil {
		return err
	}
	r.stopLocked()
	r.log.clear()
	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.CommandContext(ctx, r.engine, launchArgs(model, record.Config, r.prefs.Profile, port)...)
	cmd.Dir = filepath.Dir(r.engine)
	cmd.Stdout, cmd.Stderr = &r.log, &r.log
	cmd.WaitDelay = 3 * time.Second
	revision := r.state.Revision + 1
	r.state = RunnerState{Phase: "loading", Model: &model, Config: &record.Config, Revision: revision}
	release, err := startWorker(cmd)
	if err != nil {
		cancel()
		r.state.Phase, r.state.Error = "error", err.Error()
		return err
	}
	worker := &child{cancel: cancel, done: make(chan struct{}), origin: "http://" + net.JoinHostPort("127.0.0.1", strconv.Itoa(port))}
	r.worker = worker
	go func() {
		worker.err = cmd.Wait()
		release()
		close(worker.done)
	}()
	go r.watch(worker, record, model)
	return nil
}

func workerPort() (int, error) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer listener.Close()
	return listener.Addr().(*net.TCPAddr).Port, nil
}

func (r *Runner) watch(worker *child, record launchRecord, model Model) {
	client := &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	ticker := time.NewTicker(350 * time.Millisecond)
	defer ticker.Stop()
	timer := time.NewTimer(15 * time.Minute)
	defer timer.Stop()

	for {
		select {
		case <-worker.done:
			r.exited(worker)
			return
		case <-timer.C:
			r.mu.Lock()
			if r.worker == worker {
				r.stopLocked()
				r.state.Phase, r.state.Error = "error", "model loading timed out"
			}
			r.mu.Unlock()
			return
		case <-ticker.C:
			health := workerHealth(client, worker.origin, filepath.Base(model.Path), record.Config.Backend)
			if len(health) != 0 {
				r.mu.Lock()
				if r.worker != worker {
					r.mu.Unlock()
					return
				}
				r.state.Phase, r.state.Health = "ready", health
				r.lastGood = &record
				r.prefs.Presets[model.ID] = record.Config
				if err := writePreferences(r.prefsPath, r.prefs); err != nil {
					r.state.Warning = err.Error()
				}
				r.mu.Unlock()
				<-worker.done
				r.exited(worker)
				return
			}
		}
	}
}

func workerHealth(client *http.Client, origin, model, backend string) json.RawMessage {
	response, err := client.Get(origin + "/health")
	if err != nil {
		return nil
	}
	defer response.Body.Close()
	var raw json.RawMessage
	if response.StatusCode != http.StatusOK || json.NewDecoder(response.Body).Decode(&raw) != nil {
		return nil
	}
	var fields struct{ Model, Backend string }
	if json.Unmarshal(raw, &fields) != nil || fields.Model != model || fields.Backend != backend {
		return nil
	}
	return raw
}

func (r *Runner) exited(worker *child) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.worker != worker {
		return
	}
	r.worker = nil
	worker.cancel()
	r.state.Phase = "error"
	r.state.Health = nil
	r.state.Error = "FusionRT exited"
	if worker.err != nil {
		r.state.Error += ": " + worker.err.Error()
	}
	if line := r.log.last(); line != "" {
		r.state.Error += " · " + line
	}
}

func (r *Runner) stopLocked() {
	if worker := r.worker; worker != nil {
		r.worker = nil
		worker.cancel()
		<-worker.done
	}
}

func (r *Runner) stop() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.stopLocked()
	r.state = RunnerState{Phase: "idle", Revision: r.state.Revision + 1}
}

func (r *Runner) upstream() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.worker != nil && r.state.Phase == "ready" {
		return r.worker.origin
	}
	return ""
}

type logBuffer struct {
	mu      sync.Mutex
	lines   []string
	pending string
}

func (b *logBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	parts := strings.Split(b.pending+string(p), "\n")
	b.pending = parts[len(parts)-1]
	if len(b.pending) > 16<<10 {
		b.pending = b.pending[len(b.pending)-(16<<10):]
	}
	for _, line := range parts[:len(parts)-1] {
		line = strings.TrimSpace(line)
		if line != "" {
			b.lines = append(b.lines, strings.ToValidUTF8(line, "�"))
		}
	}
	if len(b.lines) > 2000 {
		b.lines = slices.Clone(b.lines[len(b.lines)-2000:])
	}
	return len(p), nil
}

func (b *logBuffer) clear() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.lines = nil
	b.pending = ""
}

func (b *logBuffer) last() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if line := strings.TrimSpace(b.pending); line != "" {
		return strings.ToValidUTF8(line, "�")
	}
	if len(b.lines) == 0 {
		return ""
	}
	return b.lines[len(b.lines)-1]
}

func (b *logBuffer) snapshot() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	lines := append([]string{}, b.lines...)
	if line := strings.TrimSpace(b.pending); line != "" {
		lines = append(lines, strings.ToValidUTF8(line, "�"))
	}
	return lines
}
