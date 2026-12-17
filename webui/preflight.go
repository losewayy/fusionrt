package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

func (r *Runner) preflight(parent context.Context, record launchRecord) (json.RawMessage, error) {
	if !r.preflightMu.TryLock() {
		return nil, errors.New("a memory estimate is already running")
	}
	defer r.preflightMu.Unlock()
	if r.status().Phase == "loading" {
		return nil, errors.New("wait for the current model to finish loading")
	}
	args, err := r.command(record)
	if err != nil {
		return nil, err
	}

	ctx, cancel := context.WithTimeout(parent, 120*time.Second)
	defer cancel()
	var output bytes.Buffer
	var log logBuffer
	cmd := exec.CommandContext(ctx, args[0], append(args[1:], "--preflight")...)
	cmd.Dir = filepath.Dir(args[0])
	cmd.Stdout, cmd.Stderr = &output, &log
	cmd.WaitDelay = 3 * time.Second
	release, err := startWorker(cmd)
	if err != nil {
		return nil, err
	}
	defer release()
	if err := cmd.Wait(); err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if detail := strings.TrimSpace(log.last()); detail != "" {
			return nil, errors.New(detail)
		}
		return nil, fmt.Errorf("fusionrt preflight: %w", err)
	}
	var header struct{ Schema string }
	if err := json.Unmarshal(output.Bytes(), &header); err != nil || header.Schema != "fusionrt.placement.v1" {
		return nil, errors.New("FusionRT did not return a supported memory estimate")
	}
	return json.RawMessage(output.Bytes()), nil
}
