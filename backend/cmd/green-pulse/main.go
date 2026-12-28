package main

import (
	"context"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/ArinchSup/green-pulse/backend/internal/config"
)

// shutdownTimeout is how long the server waits for in-flight requests after
// SIGTERM. It equals WriteTimeout, because no request can still succeed after
// that, and it stays under the contract's 20-second limit.
const shutdownTimeout = 15 * time.Second

func main() {
	// JSON on stdout from the very first line, even before config is read.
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

// newLogger returns a logger that writes one JSON object per line to stdout,
// dropping anything below the given level.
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
		// A client gets 5s to send its request line and headers.
		ReadHeaderTimeout: 5 * time.Second,
		// The response must be fully written 15s after the headers were read.
		WriteTimeout: 15 * time.Second,
		// Must stay above the ALB's idle timeout (60s by default), so the
		// ALB, not the backend, always closes idle connections.
		IdleTimeout: 75 * time.Second,
	}

	// SIGTERM is what Kubernetes sends; os.Interrupt is Ctrl+C on a laptop.
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()

	// Open the port first, so "server listening" is only logged once it's true.
	ln, err := net.Listen("tcp", srv.Addr)
	if err != nil {
		slog.Error("cannot open port", "addr", srv.Addr, "err", err)
		os.Exit(1)
	}
	slog.Info("server listening", "addr", srv.Addr)

	// Serve blocks while the server runs, so it gets its own goroutine.
	serveErr := make(chan error, 1)
	go func() {
		serveErr <- srv.Serve(ln)
	}()

	// Wait for whichever comes first: the server failing, or a stop signal.
	select {
	case err := <-serveErr:
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	case <-ctx.Done():
		// A stop signal arrived: shut down gracefully below.
	}
	stop() // From here on, a second Ctrl+C kills the process at once.

	slog.Info("shutdown started", "timeout", shutdownTimeout.String())
	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		slog.Error("shutdown incomplete", "err", err)
		os.Exit(1)
	}
	slog.Info("shutdown finished")
}

func runMigrate() {
	// Session 5 replaces this with real migrations; the log line keeps its shape.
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
