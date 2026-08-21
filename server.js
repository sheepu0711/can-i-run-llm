// Can I Run LLM - local server
// Serves the static frontend and exposes /api/hardware for machine detection.
const http = require('http');
const fs = require('fs');
const path = require('path');
const { execFile } = require('child_process');

const PORT = 3456;
const PUBLIC_DIR = path.join(__dirname, 'public');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

function execFileAsync(cmd, args, timeoutMs = 10000) {
  return new Promise((resolve) => {
    execFile(cmd, args, { timeout: timeoutMs, windowsHide: true }, (err, stdout) => {
      if (err) {
        resolve(null);
        return;
      }
      resolve(stdout.trim());
    });
  });
}

async function detectGpus() {
  // NVIDIA first (most detail), then generic Windows video controllers as fallback.
  const nvidiaOut = await execFileAsync('nvidia-smi', [
    '--query-gpu=name,memory.total',
    '--format=csv,noheader,nounits',
  ]);
  if (nvidiaOut) {
    return nvidiaOut
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line) => {
        const [name, vram] = line.split(',').map((s) => s.trim());
        return { name, vramMB: Number(vram) || 0, vendor: 'nvidia' };
      });
  }

  const psOut = await execFileAsync('powershell', [
    '-NoProfile',
    '-Command',
    'Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name)|$($_.AdapterRAM)" }',
  ]);
  if (!psOut) return [];
  return psOut
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => {
      const [name, ram] = line.split('|');
      return {
        name: (name || 'Unknown GPU').trim(),
        vramMB: Math.round((Number(ram) || 0) / (1024 * 1024)),
        vendor: 'unknown',
      };
    });
}

async function detectSystemDarwin() {
  const memOut = await execFileAsync('sysctl', ['-n', 'hw.memsize']);
  const cpuOut = await execFileAsync('sysctl', ['-n', 'machdep.cpu.brand_string']);
  const coresOut = await execFileAsync('sysctl', ['-n', 'hw.physicalcpu']);
  const threadsOut = await execFileAsync('sysctl', ['-n', 'hw.logicalcpu']);
  return {
    platform: process.platform,
    arch: process.arch,
    ramMB: Math.round((Number(memOut) || 0) / (1024 * 1024)),
    cpuName: (cpuOut || 'Apple Silicon').trim(),
    cores: Number(coresOut) || 0,
    threads: Number(threadsOut) || 0,
  };
}

async function detectSystem() {
  if (process.platform === 'darwin') return detectSystemDarwin();
  const psOut = await execFileAsync('powershell', [
    '-NoProfile',
    '-Command',
    '$cs = Get-CimInstance Win32_ComputerSystem; $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; ' +
      '"$($cs.TotalPhysicalMemory)|$($cpu.Name)|$($cpu.NumberOfCores)|$($cpu.NumberOfLogicalProcessors)"',
  ]);
  const base = { platform: process.platform, arch: process.arch };
  if (!psOut) return { ...base, ramMB: 0, cpuName: 'Unknown CPU', cores: 0, threads: 0 };
  const [ramBytes, cpuName, cores, threads] = psOut.split('|');
  return {
    ...base,
    ramMB: Math.round((Number(ramBytes) || 0) / (1024 * 1024)),
    cpuName: (cpuName || 'Unknown CPU').trim(),
    cores: Number(cores) || 0,
    threads: Number(threads) || 0,
  };
}

async function handleHardware(res) {
  try {
    const [gpus, system] = await Promise.all([detectGpus(), detectSystem()]);
    const payload = JSON.stringify({ success: true, data: { gpus, ...system }, error: null });
    res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(payload);
  } catch (err) {
    res.writeHead(500, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify({ success: false, data: null, error: 'Hardware detection failed' }));
  }
}

function serveStatic(req, res) {
  const urlPath = decodeURIComponent(new URL(req.url, `http://localhost:${PORT}`).pathname);
  const relPath = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
  const filePath = path.join(PUBLIC_DIR, relPath);

  // Prevent path traversal outside the public directory.
  if (!filePath.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    res.end(data);
  });
}

const server = http.createServer((req, res) => {
  if (req.url.startsWith('/api/hardware')) {
    handleHardware(res);
    return;
  }
  serveStatic(req, res);
});

server.listen(PORT, () => {
  console.log(`Can I Run LLM running at http://localhost:${PORT}`);
});
