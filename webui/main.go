package main

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed dist
var webAssets embed.FS

func main() {
	if err := run(); err != nil {
		if value := flag.Lookup("no-browser"); value != nil && value.Value.String() == "false" {
			reportStartupError(err)
		}
		log.Fatal(err)
	}
}

func findEngine(explicit string) (string, error) {
	if explicit == "" {
		self, err := os.Executable()
		if err != nil {
			return "", err
		}
		name := "fusionrt"
		if runtime.GOOS == "windows" {
			name += ".exe"
		}
		explicit = filepath.Join(filepath.Dir(self), name)
		if _, err := os.Stat(explicit); errors.Is(err, fs.ErrNotExist) {
			explicit, err = exec.LookPath("fusionrt")
			if err != nil {
				return "", errors.New("put the FusionRT executable next to the launcher or set --engine")
			}
		}
	}
	absolute, err := filepath.Abs(explicit)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(absolute)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", errors.New("the engine path is not an executable file")
	}
	return absolute, nil
}

func run() error {
	engineFlag := flag.String("engine", os.Getenv("FUSIONRT_BIN"), "path to the FusionRT executable")
	dataDir := flag.String("data-dir", "", "launcher settings directory")
	modelDir := flag.String("models-dir", "", "register a model directory on startup")
	profileFlag := flag.String("profile", "", "register a hardware profile on startup")
	port := flag.Int("port", 5190, "port on the local loopback interface")
	noBrowser := flag.Bool("no-browser", false, "do not open the default browser")
	flag.Parse()

	engine, err := findEngine(*engineFlag)
	if err != nil {
		return err
	}
	requestedHost := net.JoinHostPort("127.0.0.1", strconv.Itoa(*port))
	listener, err := net.Listen("tcp4", requestedHost)
	if err != nil {
		if !*noBrowser && *modelDir == "" && *profileFlag == "" && *dataDir == "" && sameLauncher(requestedHost, engine) {
			return openBrowser("http://" + requestedHost)
		}
		return err
	}
	defer listener.Close()
	if *dataDir == "" {
		base, err := os.UserConfigDir()
		if err != nil {
			return err
		}
		*dataDir = filepath.Join(base, "FusionRT", "launcher")
	}
	prefsPath := filepath.Join(*dataDir, "settings.json")
	prefs, err := readPreferences(prefsPath)
	if err != nil {
		return fmt.Errorf("read launcher settings: %w", err)
	}
	if *modelDir != "" || *profileFlag != "" {
		if *modelDir != "" {
			if err = setPath(&prefs, "directory", *modelDir); err != nil {
				return err
			}
		}
		if *profileFlag != "" {
			if err = setPath(&prefs, "profile", *profileFlag); err != nil {
				return err
			}
		}
		if err = writePreferences(prefsPath, prefs); err != nil {
			return err
		}
	}

	runner := &Runner{engine: engine, prefsPath: prefsPath, prefs: prefs, models: catalog(prefs), state: RunnerState{Phase: "idle", Revision: uint64(time.Now().UnixMilli())}}
	defer runner.stop()
	host := listener.Addr().String()
	origin := "http://" + host
	assets, err := fs.Sub(webAssets, "dist")
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	web := &http.Server{Handler: routes(runner, assets, host, origin, stop), ReadHeaderTimeout: 5 * time.Second, IdleTimeout: 45 * time.Second}
	done := make(chan error, 1)
	go func() { done <- web.Serve(listener) }()
	log.Print(origin)
	if !*noBrowser {
		go func() {
			if err := openBrowser(origin); err != nil {
				log.Print(err)
			}
		}()
	}

	select {
	case <-ctx.Done():
		drain, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		go runner.stop()
		if err := web.Shutdown(drain); err != nil {
			return web.Close()
		}
		return nil
	case err := <-done:
		return err
	}
}

func sameLauncher(host, engine string) bool {
	client := &http.Client{Timeout: time.Second}
	request, err := http.NewRequest(http.MethodGet, "http://"+host+"/api/launcher/library", nil)
	if err != nil {
		return false
	}
	request.Header.Set("X-FusionRT-Launcher", "1")
	response, err := client.Do(request)
	if err != nil {
		return false
	}
	defer response.Body.Close()
	var library struct{ Engine, Platform string }
	if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&library) != nil ||
		library.Platform != runtime.GOOS {
		return false
	}
	if runtime.GOOS == "windows" {
		return strings.EqualFold(library.Engine, engine)
	}
	return library.Engine == engine
}

func setPath(p *Preferences, kind, path string) error {
	if kind == "profile" && path == "" {
		p.Profile = ""
		return nil
	}
	path, err := localPath(path)
	if err != nil {
		return err
	}
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	switch kind {
	case "directory":
		if !info.IsDir() {
			return errors.New("select a model directory")
		}
		if !slices.Contains(p.Directories, path) {
			p.Directories = append(p.Directories, path)
		}
	case "profile":
		if !info.Mode().IsRegular() || !strings.EqualFold(filepath.Ext(path), ".json") {
			return errors.New("select a JSON hardware profile")
		}
		p.Profile = path
	case "model":
		if _, err := describeModel(path); err != nil {
			return err
		}
		if !slices.Contains(p.Files, path) {
			p.Files = append(p.Files, path)
		}
	default:
		return errors.New("unknown library entry")
	}
	return nil
}

type libraryChange struct {
	Kind   string `json:"kind"`
	Path   string `json:"path"`
	Remove bool   `json:"remove"`
}

func libraryView(r *Runner) map[string]any {
	prefs, models := r.libraries()
	return map[string]any{
		"models": models, "directories": prefs.Directories, "profile": prefs.Profile,
		"presets": prefs.Presets, "engine": r.engine, "platform": runtime.GOOS,
		"defaults": defaultConfig,
	}
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func fail(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}

func decode(w http.ResponseWriter, request *http.Request, value any) bool {
	d := json.NewDecoder(http.MaxBytesReader(w, request.Body, 64<<10))
	d.DisallowUnknownFields()
	if err := d.Decode(value); err != nil {
		fail(w, http.StatusBadRequest, err)
		return false
	}
	if d.Decode(new(any)) != io.EOF {
		fail(w, http.StatusBadRequest, errors.New("expected one JSON object"))
		return false
	}
	return true
}

func routes(r *Runner, assets fs.FS, host, origin string, quit func()) http.Handler {
	var picker sync.Mutex
	mux := http.NewServeMux()
	mux.Handle("GET /", http.FileServer(http.FS(assets)))
	mux.HandleFunc("GET /api/launcher/state", func(w http.ResponseWriter, req *http.Request) {
		writeJSON(w, http.StatusOK, r.status())
	})
	mux.HandleFunc("GET /api/launcher/library", func(w http.ResponseWriter, req *http.Request) {
		writeJSON(w, http.StatusOK, libraryView(r))
	})
	mux.HandleFunc("GET /api/launcher/logs", func(w http.ResponseWriter, req *http.Request) {
		writeJSON(w, http.StatusOK, r.log.snapshot())
	})
	mux.HandleFunc("POST /api/launcher/scan", func(w http.ResponseWriter, req *http.Request) {
		r.refresh()
		writeJSON(w, http.StatusOK, libraryView(r))
	})
	mux.HandleFunc("POST /api/launcher/library", func(w http.ResponseWriter, req *http.Request) {
		var input libraryChange
		if !decode(w, req, &input) {
			return
		}
		err := r.writeCatalog(func(p *Preferences) error {
			if !input.Remove {
				return setPath(p, input.Kind, input.Path)
			}
			switch input.Kind {
			case "directory":
				p.Directories = slices.DeleteFunc(p.Directories, func(path string) bool { return path == input.Path })
			case "model":
				p.Files = slices.DeleteFunc(p.Files, func(path string) bool { return path == input.Path })
			default:
				return errors.New("unknown library entry")
			}
			return nil
		})
		if err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, libraryView(r))
	})
	mux.HandleFunc("POST /api/launcher/pick", func(w http.ResponseWriter, req *http.Request) {
		var input struct {
			Kind string `json:"kind"`
		}
		if !decode(w, req, &input) {
			return
		}
		if !slices.Contains([]string{"model", "directory", "profile"}, input.Kind) {
			fail(w, http.StatusBadRequest, errors.New("unknown file dialog"))
			return
		}
		if !picker.TryLock() {
			fail(w, http.StatusConflict, errPickerBusy)
			return
		}
		defer picker.Unlock()
		path, err := pickPath(input.Kind)
		if err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"path": path})
	})
	mux.HandleFunc("POST /api/launcher/preflight", func(w http.ResponseWriter, req *http.Request) {
		var input launchRecord
		if !decode(w, req, &input) {
			return
		}
		report, err := r.preflight(req.Context(), input)
		if err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, report)
	})
	mux.HandleFunc("POST /api/launcher/load", func(w http.ResponseWriter, req *http.Request) {
		var input launchRecord
		if !decode(w, req, &input) {
			return
		}
		if err := r.launch(input); err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusAccepted, r.status())
	})
	mux.HandleFunc("POST /api/launcher/restore", func(w http.ResponseWriter, req *http.Request) {
		if err := r.restore(); err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusAccepted, r.status())
	})
	mux.HandleFunc("POST /api/launcher/unload", func(w http.ResponseWriter, req *http.Request) {
		r.stop()
		writeJSON(w, http.StatusOK, r.status())
	})
	mux.HandleFunc("POST /api/launcher/command", func(w http.ResponseWriter, req *http.Request) {
		var input launchRecord
		if !decode(w, req, &input) {
			return
		}
		args, err := r.command(input)
		if err != nil {
			fail(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, args)
	})
	mux.HandleFunc("POST /api/launcher/quit", func(w http.ResponseWriter, req *http.Request) {
		w.WriteHeader(http.StatusNoContent)
		quit()
	})

	transport := &http.Transport{DisableCompression: true, DialContext: (&net.Dialer{Timeout: 2 * time.Second}).DialContext,
		IdleConnTimeout: 30 * time.Second, MaxIdleConnsPerHost: 2}
	for _, path := range []string{"GET /health", "GET /v1/models", "GET /v1/telemetry", "GET /v1/telemetry/stream",
		"POST /v1/chat/completions", "POST /v1/completions", "POST /v1/responses", "POST /v1/messages"} {
		mux.HandleFunc(path, func(w http.ResponseWriter, req *http.Request) {
			upstream := r.upstream()
			if upstream == "" {
				fail(w, http.StatusServiceUnavailable, errors.New("no model is ready"))
				return
			}
			target, _ := url.Parse(upstream)
			proxy := httputil.NewSingleHostReverseProxy(target)
			proxy.Transport = transport
			proxy.FlushInterval = -1
			proxy.ErrorHandler = func(w http.ResponseWriter, req *http.Request, err error) {
				fail(w, http.StatusBadGateway, errors.New("the inference worker disconnected"))
			}
			req.Body = http.MaxBytesReader(w, req.Body, 16<<20)
			proxy.ServeHTTP(w, req)
		})
	}

	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Host != host || (req.Header.Get("Origin") != "" && req.Header.Get("Origin") != origin) {
			fail(w, http.StatusForbidden, errors.New("request must come from the local launcher"))
			return
		}
		if strings.HasPrefix(req.URL.Path, "/api/launcher/") && req.Header.Get("X-FusionRT-Launcher") != "1" {
			fail(w, http.StatusForbidden, errors.New("missing launcher request header"))
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
		mux.ServeHTTP(w, req)
	})
}
