import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async redirects() {
    // The Work page was renamed to Journey; keep old links working.
    return [{ source: "/work", destination: "/journey", permanent: true }];
  },
};

export default nextConfig;
