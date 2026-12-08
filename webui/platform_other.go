//go:build !windows

package main

import (
	"errors"
	"os/exec"
	"runtime"
	"strings"
)

var errPickerBusy = errors.New("a file dialog is already open")

func startWorker(cmd *exec.Cmd) (func(), error) {
	return func() {}, cmd.Start()
}

func openBrowser(url string) error {
	command := "xdg-open"
	if runtime.GOOS == "darwin" {
		command = "open"
	}
	return exec.Command(command, url).Run()
}

func reportStartupError(error) {}

func canonicalPath(path string) string { return path }

func pickPath(kind string) (string, error) {
	picker, err := exec.LookPath("zenity")
	if err != nil {
		return "", errors.New("system picker unavailable; enter the path in Settings")
	}
	args := []string{"--file-selection"}
	switch kind {
	case "directory":
		args = append(args, "--directory")
	case "profile":
		args = append(args, "--file-filter=*.json")
	default:
		args = append(args, "--file-filter=*.gguf *.safetensors *.safetensors.index.json")
	}
	out, err := exec.Command(picker, args...).Output()
	var status *exec.ExitError
	if errors.As(err, &status) && status.ExitCode() == 1 {
		return "", nil
	}
	return strings.TrimRight(string(out), "\r\n"), err
}
