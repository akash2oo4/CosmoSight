import type { Metadata, Viewport } from "next";
import { Epilogue, JetBrains_Mono } from "next/font/google";
import type { CSSProperties, ReactNode } from "react";
import "./globals.css";

const epilogue = Epilogue({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-display",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "CosmoSight Observatory",
  description:
    "Interactive multimodal deep learning observatory for galaxies, optical spectra, and exoplanet transits.",
  icons: {
    icon: "/favicon.svg",
  },
};

export const viewport: Viewport = {
  themeColor: "#0a0d14",
  colorScheme: "dark",
};

const htmlFontStyle = {
  "--font-text": "var(--font-display), system-ui, sans-serif",
} as CSSProperties;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html
      lang="en"
      className={`${epilogue.variable} ${jetbrainsMono.variable}`}
      style={htmlFontStyle}
    >
      <body className="bg-[#0a0d14] text-[#e9edf3] antialiased">{children}</body>
    </html>
  );
}
