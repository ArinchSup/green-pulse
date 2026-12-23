// Package config reads the backend's settings from environment variables.
// The platform contract allows no other source: no files, no flags.
package config

import (
	"fmt"
	"log/slog"
	"os"
)

// Config holds every setting the backend reads at startup.
type Config struct {
	LogLevel slog.Level
}

// Load reads the environment once and checks it, so a bad setting stops the
// program at startup instead of causing strange behavior later.
func Load() (Config, error) {
	var cfg Config

	cfg.LogLevel = slog.LevelInfo
	if raw := os.Getenv("LOG_LEVEL"); raw != "" {
		if err := cfg.LogLevel.UnmarshalText([]byte(raw)); err != nil {
			return Config{}, fmt.Errorf("LOG_LEVEL %q: want debug, info, warn or error", raw)
		}
	}

	return cfg, nil
}
