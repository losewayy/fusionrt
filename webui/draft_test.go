package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestDraftLaunchAndCatalog(t *testing.T) {
	root := t.TempDir()
	write := func(path string) string {
		t.Helper()
		name := filepath.Join(root, path)
		if err := os.MkdirAll(filepath.Dir(name), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
		return name
	}
	index := write("model.safetensors.index.json")
	write("config.json")
	if _, err := describeModel(index); err == nil {
		t.Fatal("missing tokenizer accepted")
	}
	write("tokenizer-compat/tokenizer.json")
	model, err := describeModel(index)
	if err != nil {
		t.Fatal(err)
	}
	c := defaultConfig
	c.DFlash2 = filepath.Dir(write("draft folder/config.json"))
	c.MoEFprof = write("expert heat.fprof")
	if c.validate() == nil {
		t.Fatal("missing draft weights accepted")
	}
	write("draft folder/model.safetensors")
	if err := c.validate(); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	var restored LaunchConfig
	if err := json.Unmarshal(raw, &restored); err != nil || restored != c {
		t.Fatal("preset did not round trip", err)
	}
	r := Runner{models: []Model{model}, engine: "fusionrt", prefs: Preferences{Profile: "device.json"}}
	cmd, err := r.command(launchRecord{Config: c, ModelID: model.ID})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cmd[1:], launchArgs(model, c, "device.json", 8080)) {
		t.Fatal("command and launch differ")
	}
	for option, want := range map[string]string{"--dflash2": c.DFlash2, "--moe-fprof": c.MoEFprof, "--profile": "device.json"} {
		i := slices.Index(cmd, option)
		if i < 0 || i+1 >= len(cmd) || cmd[i+1] != want {
			t.Fatalf("missing %s: %v", option, cmd)
		}
	}
	if !slices.Contains(cmd, "--adaptive-draft") || slices.Contains(cmd, "--spec-mtp") {
		t.Fatal(cmd)
	}
	if slices.Contains(launchArgs(model, defaultConfig, "", 1), "--dflash2") {
		t.Fatal("legacy preset changed")
	}
	for _, change := range []func(*LaunchConfig){
		func(c *LaunchConfig) { c.Backend = "vulkan" },
		func(c *LaunchConfig) { c.Slots = 2 },
		func(c *LaunchConfig) { c.MTP = "on" },
		func(c *LaunchConfig) { c.MoEFprof = filepath.Join(root, "missing.fprof") },
		func(c *LaunchConfig) { c.DFlash2 = "relative" },
	} {
		bad := c
		change(&bad)
		if bad.validate() == nil {
			t.Fatalf("invalid config accepted: %+v", bad)
		}
	}
}
