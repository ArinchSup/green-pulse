package config

import (
	"log/slog"
	"testing"
)

func TestLoadLogLevel(t *testing.T) {
	tests := []struct {
		name    string
		env     string
		want    slog.Level
		wantErr bool
	}{
		{name: "empty defaults to info", env: "", want: slog.LevelInfo},
		{name: "debug", env: "debug", want: slog.LevelDebug},
		{name: "upper case works", env: "WARN", want: slog.LevelWarn},
		{name: "error", env: "error", want: slog.LevelError},
		{name: "unknown name is rejected", env: "verbose", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LOG_LEVEL", tt.env)

			cfg, err := Load()
			if tt.wantErr {
				if err == nil {
					t.Fatalf("Load() succeeded, want an error")
				}
				return
			}
			if err != nil {
				t.Fatalf("Load() error: %v", err)
			}
			if cfg.LogLevel != tt.want {
				t.Errorf("LogLevel = %v, want %v", cfg.LogLevel, tt.want)
			}
		})
	}
}
