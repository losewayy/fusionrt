package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
)

type Model struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Path   string `json:"path"`
	Format string `json:"format"`
	Size   int64  `json:"size"`
}

type LaunchConfig struct {
	Backend      string `json:"backend"`
	Context      int    `json:"context"`
	KV           string `json:"kv"`
	Slots        int    `json:"slots"`
	Fit          string `json:"fit"`
	Graph        string `json:"graph"`
	MTP          string `json:"mtp"`
	DFlash2      string `json:"dflash2"`
	MoEFprof     string `json:"moeFprof"`
	KVVRAM       int    `json:"kvVram"`
	HostKV       int    `json:"hostKV"`
	VulkanDevice int    `json:"vulkanDevice"`
}

var defaultConfig = LaunchConfig{Backend: "cuda", Context: 8192, KV: "auto", Slots: 1, Fit: "auto", Graph: "auto", MTP: "auto"}

func regularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func (c LaunchConfig) validate() error {
	if c.Backend != "cuda" && c.Backend != "vulkan" {
		return errors.New("unknown inference backend")
	}
	if c.Context < 128 || c.Context > 1048576 || c.Slots < 1 || c.Slots > 256 {
		return errors.New("context or slot count is outside the supported launcher range")
	}
	if !slices.Contains([]string{"auto", "f32", "f16", "bf16", "fp8", "q8_0", "k8v4", "k4v4", "nvfp4", "tq3"}, c.KV) {
		return errors.New("unknown KV cache format")
	}
	if c.Backend == "vulkan" && (c.KV == "nvfp4" || c.KV == "tq3") {
		return errors.New("nvfp4 and tq3 KV cache formats require CUDA")
	}
	for _, setting := range []string{c.Fit, c.Graph, c.MTP} {
		if !slices.Contains([]string{"auto", "on", "off"}, setting) {
			return errors.New("expected auto, on, or off")
		}
	}
	if c.KVVRAM < 0 || c.HostKV < 0 || c.KVVRAM > 1048576 || c.HostKV > 1048576 || c.VulkanDevice < 0 {
		return errors.New("invalid memory limit or device index")
	}
	if c.Backend == "vulkan" && (c.Fit != "auto" || c.Graph != "auto" || c.KVVRAM != 0 || c.HostKV != 0) {
		return errors.New("weight streaming, CUDA Graph and KV memory limits require CUDA")
	}
	if c.Backend != "cuda" && (c.DFlash2 != "" || c.MoEFprof != "") {
		return errors.New("DFlash 2 and MoE heat profiles require CUDA")
	}
	if c.DFlash2 != "" {
		if c.MTP == "on" || c.Slots != 1 {
			return errors.New("DFlash 2 needs one slot and native MTP set to Auto or Off")
		}
		if !filepath.IsAbs(c.DFlash2) {
			return errors.New("select an absolute DFlash 2 checkpoint directory")
		}
		if !regularFile(filepath.Join(c.DFlash2, "config.json")) ||
			!(regularFile(filepath.Join(c.DFlash2, "model.safetensors")) ||
				regularFile(filepath.Join(c.DFlash2, "model.safetensors.index.json"))) {
			return errors.New("DFlash 2 directory needs config.json and Safetensors weights or index")
		}
	}
	if c.MoEFprof != "" {
		if !filepath.IsAbs(c.MoEFprof) || !strings.EqualFold(filepath.Ext(c.MoEFprof), ".fprof") {
			return errors.New("select an absolute .fprof path")
		}
		if !regularFile(c.MoEFprof) {
			return errors.New("MoE heat profile not found")
		}
	}
	if c.MTP == "on" && c.Slots > 1 {
		return errors.New("forced native MTP requires one slot")
	}
	return nil
}

type Preferences struct {
	Directories []string                `json:"directories"`
	Files       []string                `json:"files"`
	Profile     string                  `json:"profile"`
	Presets     map[string]LaunchConfig `json:"presets"`
}

func readPreferences(path string) (Preferences, error) {
	p := Preferences{Presets: map[string]LaunchConfig{}}
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return p, nil
	}
	if err != nil {
		return p, err
	}
	if err = json.Unmarshal(raw, &p); err != nil {
		return p, err
	}
	if p.Presets == nil {
		p.Presets = map[string]LaunchConfig{}
	}
	return p, nil
}

func writePreferences(path string, p Preferences) error {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), "settings-*.json")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, writeErr := f.Write(raw)
	if err := f.Close(); err != nil {
		return err
	}
	if writeErr != nil {
		return writeErr
	}
	return os.Rename(f.Name(), path)
}

func localPath(path string) (string, error) {
	if !filepath.IsAbs(path) {
		return "", errors.New("choose an absolute path")
	}
	path = filepath.Clean(path)
	resolved, err := filepath.EvalSymlinks(path)
	if err == nil {
		return canonicalPath(resolved), nil
	}
	// Some Windows junction targets can be opened even when Go cannot
	// canonicalize a descendant. Keep the verified path in that case.
	if _, err := os.Stat(path); err != nil {
		return "", err
	}
	return canonicalPath(path), nil
}

func describeModel(path string) (Model, error) {
	path, err := localPath(path)
	if err != nil {
		return Model{}, err
	}
	info, err := os.Stat(path)
	if err != nil {
		return Model{}, err
	}
	ext := filepath.Ext(info.Name())
	format := strings.ToLower(ext)
	name := strings.TrimSuffix(info.Name(), ext)
	if strings.HasSuffix(strings.ToLower(info.Name()), ".safetensors.index.json") {
		format = ".safetensors"
		name = filepath.Base(filepath.Dir(path))
	} else if format == ".safetensors" && strings.HasPrefix(name, "model-") && strings.Contains(name, "-of-") {
		return Model{}, errors.New("select the Safetensors index instead of a shard")
	} else if info.Name() == "model.safetensors" {
		name = filepath.Base(filepath.Dir(path))
	}
	if !info.Mode().IsRegular() || (format != ".gguf" && format != ".safetensors") ||
		strings.Contains(strings.ToLower(info.Name()), "mmproj") {
		return Model{}, errors.New("select a GGUF or Safetensors weight file")
	}
	if format == ".safetensors" {
		dir := filepath.Dir(path)
		if !regularFile(filepath.Join(dir, "config.json")) {
			return Model{}, errors.New("Safetensors chat models require config.json next to the weights")
		}
		// Match the tokenizer search order used by the engine.
		if !regularFile(filepath.Join(dir, "tokenizer.json")) &&
			!regularFile(filepath.Join(dir, "tokenizer-compat", "tokenizer.json")) {
			return Model{}, errors.New("missing tokenizer.json or tokenizer-compat/tokenizer.json")
		}
	}
	idPath := path
	if runtime.GOOS == "windows" {
		idPath = strings.ToLower(idPath)
	}
	id := sha256.Sum256([]byte(idPath))
	return Model{
		ID: hex.EncodeToString(id[:16]), Name: name,
		Path: path, Format: strings.TrimPrefix(format, "."), Size: modelBytes(path, info),
	}, nil
}

func modelBytes(path string, info fs.FileInfo) int64 {
	if !strings.HasSuffix(strings.ToLower(info.Name()), ".safetensors.index.json") {
		return info.Size()
	}
	var total int64
	dir := filepath.Dir(path)
	entries, _ := os.ReadDir(dir)
	for _, item := range entries {
		if strings.HasSuffix(item.Name(), ".safetensors") {
			if stat, err := item.Info(); err == nil && stat.Mode().IsRegular() {
				total += stat.Size()
			}
		}
	}
	return total
}

func catalog(p Preferences) []Model {
	list := make([]Model, 0)
	seen := map[string]bool{}
	add := func(path string) {
		m, err := describeModel(path)
		if err == nil && !seen[m.ID] {
			seen[m.ID] = true
			list = append(list, m)
		}
	}
	for _, path := range p.Files {
		add(path)
	}
	for _, dir := range p.Directories {
		// Open the user-selected root even if it is a Windows junction. WalkDir
		// still skips directory links discovered inside that root.
		fs.WalkDir(os.DirFS(dir), ".", func(path string, entry fs.DirEntry, err error) error {
			lower := strings.ToLower(path)
			if err == nil && !entry.IsDir() &&
				(slices.Contains([]string{".gguf", ".safetensors"}, filepath.Ext(lower)) || strings.HasSuffix(lower, ".safetensors.index.json")) {
				add(filepath.Join(dir, filepath.FromSlash(path)))
			}
			return nil
		})
	}
	sort.Slice(list, func(i, j int) bool {
		if list[i].Name == list[j].Name {
			return list[i].Path < list[j].Path
		}
		return strings.ToLower(list[i].Name) < strings.ToLower(list[j].Name)
	})
	return list
}
