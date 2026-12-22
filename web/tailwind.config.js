/** Design tokens from PRD §10.6. Brand green is provisional pending brand-kit confirmation. */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        groww: {
          DEFAULT: "#00B386",
          dark: "#009871",
          soft: "#E9F8F4",
        },
        ink: "#1A1A1A",
        muted: "#6B7280",
        line: "#E5E7EB",
        surface: "#F7F8FA",
      },
      maxWidth: {
        content: "760px",
      },
      borderRadius: {
        card: "12px",
        composer: "16px",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
      },
      boxShadow: {
        composer: "0 8px 24px rgba(17, 24, 39, 0.08)",
      },
    },
  },
  plugins: [],
};
