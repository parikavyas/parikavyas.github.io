import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async redirects() {
    // Pages that were renamed; keep old links working.
    return [
      { source: "/work", destination: "/journey", permanent: true },
      { source: "/wonder-and-purpose", destination: "/sandbox", permanent: true },
      { source: "/wonder-and-purpose/:path*", destination: "/sandbox/:path*", permanent: true },
      { source: "/beyond-the-desk", destination: "/side-quests", permanent: true },
      { source: "/beyond-the-desk/:path*", destination: "/side-quests/:path*", permanent: true },
    ];
  },
};

export default nextConfig;
