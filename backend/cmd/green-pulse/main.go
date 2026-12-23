package main

import (
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/ArinchSup/green-pulse/backend/internal/config"
)

func main() {
	// JSON on stdout before config
	slog.SetDefault(newLogger(slog.LevelInfo))

	cfg, err := config.Load()
	if err != nil {
		slog.Error("invalid config", "err", err)
		os.Exit(1)
	}
	slog.SetDefault(newLogger(cfg.LogLevel))

	if len(os.Args) < 2 {
		slog.Error("usage: green-pulse <server|migrate>")
		os.Exit(2)
	}

	switch os.Args[1] {
	case "server":
		runServer()
	case "migrate":
		runMigrate()
	default:
		slog.Error("unknown command", "command", os.Args[1], "want", "server or migrate")
		os.Exit(2)
	}
}

func newLogger(level slog.Level) *slog.Logger {
	return slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: level}))
}

func runServer() {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", handleHealthz)
	mux.HandleFunc("GET /readyz", handleReadyz)
	slog.Debug("routes registered", "routes", []string{"GET /healthz", "GET /readyz"})

	srv := &http.Server{
		Addr:    ":8080",
		Handler: mux,
		// A client gets 5s to request line and headers
		ReadHeaderTimeout: 5 * time.Second,
		// The response must fully written in 15s after the headers are read
		WriteTimeout: 15 * time.Second,
		// Stay above ALB's idle timeout (60s), so ALB is the one who close the idle connections not backend.
		IdleTimeout: 75 * time.Second,
	}

	slog.Info("server listening", "addr", srv.Addr)
	if err := srv.ListenAndServe(); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}

func runMigrate() {
	slog.Info("migrate finished", "applied", 0)
}

func handleHealthz(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func handleReadyz(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ready"}`))
}
