const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const vscode = require("vscode");

const MAX_RESPONSE_BYTES = 1024 * 1024;
const REFRESH_TIMEOUT_MS = 15000;

const DEFAULT_GATEWAY_PORT = 8317;
const LOOPBACK_HOSTS = new Map([
  ["127.0.0.1", "127.0.0.1"],
  ["localhost", "127.0.0.1"],
  ["::1", "::1"],
]);

function readGatewayConfig() {
  const configuredPath = vscode.workspace
    .getConfiguration("chatgptUsage")
    .get("gatewayConfigPath");
  if (typeof configuredPath !== "string" || !configuredPath.trim()) {
    throw new Error("chatgptUsage.gatewayConfigPath is not configured.");
  }
  const trimmedPath = configuredPath.trim();
  const configPath = trimmedPath.startsWith("~/")
    ? path.join(os.homedir(), trimmedPath.slice(2))
    : path.resolve(trimmedPath);
  const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
  const port = config.port === undefined ? DEFAULT_GATEWAY_PORT : Number(config.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid gateway port in ${configPath}`);
  }
  const rawHost = typeof config.host === "string" ? config.host.trim().toLowerCase() : "127.0.0.1";
  const hostname = LOOPBACK_HOSTS.get(rawHost || "127.0.0.1");
  if (!hostname) {
    throw new Error("Usage extension only connects to a loopback gateway.");
  }
  const apiKeys = Array.isArray(config.api_keys) ? config.api_keys : [];
  return { hostname, port, apiKey: apiKeys[0] || "" };
}

function fetchUsage({ hostname = "127.0.0.1", port, apiKey }) {
  return new Promise((resolve, reject) => {
    const request = http.get(
      {
        hostname,
        port,
        path: "/v1/usage",
        headers: apiKey ? { "x-api-key": apiKey } : {},
        timeout: REFRESH_TIMEOUT_MS,
      },
      (response) => {
        const chunks = [];
        let size = 0;
        response.on("error", reject);
        response.on("aborted", () => reject(new Error("Usage response was aborted.")));
        response.on("data", (chunk) => {
          size += chunk.length;
          if (size > MAX_RESPONSE_BYTES) {
            request.destroy(new Error("Usage response exceeds 1 MiB."));
            return;
          }
          chunks.push(chunk);
        });
        response.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let data;
          try {
            data = JSON.parse(text);
          } catch {
            reject(new Error(`Gateway returned invalid JSON (HTTP ${response.statusCode}).`));
            return;
          }
          if (response.statusCode < 200 || response.statusCode >= 300) {
            reject(new Error(data?.error?.message || `Gateway returned HTTP ${response.statusCode}.`));
            return;
          }
          resolve(data);
        });
      },
    );
    request.on("timeout", () => request.destroy(new Error("Usage request timed out.")));
    request.on("error", reject);
  });
}

function shortWindow(seconds) {
  if (seconds <= 6 * 60 * 60) return "5h";
  if (seconds <= 2 * 24 * 60 * 60) return "1d";
  return "7d";
}

function describeWindow(name, window) {
  const label = shortWindow(window.limit_window_seconds);
  const reset = Number.isFinite(window.reset_at)
    ? new Date(window.reset_at * 1000).toLocaleString()
    : "unknown";
  return `${name} (${label}): ${window.used_percent}% used; resets ${reset}`;
}

function formatUsage(data) {
  const windows = [
    ["primary", data.primary_window],
    ["secondary", data.secondary_window],
  ].filter(([, window]) => window && Number.isFinite(window.used_percent));
  if (!windows.length) throw new Error("Gateway response contains no usage windows.");
  const label = windows
    .map(([, window]) => `${shortWindow(window.limit_window_seconds)} ${Math.round(window.used_percent)}%`)
    .join(" · ");
  const details = windows.map(([name, window]) => describeWindow(name, window));
  if (data.plan_type) details.unshift(`ChatGPT plan: ${data.plan_type}`);
  if (data.limit_reached) details.unshift("ChatGPT usage limit reached.");
  return { label: `GPT ${label}`, tooltip: details.join("\n") };
}

function activate(context) {
  const output = vscode.window.createOutputChannel("ChatGPT Usage");
  const status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 10);
  status.command = "chatgptUsage.refresh";
  status.text = "$(sync~spin) GPT usage";
  status.tooltip = "Loading ChatGPT usage…";
  status.show();

  let refreshInProgress = false;
  const refresh = async () => {
    if (refreshInProgress) return;
    refreshInProgress = true;
    status.text = "$(sync~spin) GPT usage";
    try {
      const report = formatUsage(await fetchUsage(readGatewayConfig()));
      status.text = report.label;
      status.tooltip = `${report.tooltip}\nClick to refresh.`;
      output.appendLine(`Updated usage at ${new Date().toISOString()}.`);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      status.text = "$(warning) GPT usage unavailable";
      status.tooltip = `${message}\nClick to retry.`;
      output.appendLine(`Usage refresh failed: ${message}`);
    } finally {
      refreshInProgress = false;
    }
  };

  const command = vscode.commands.registerCommand("chatgptUsage.refresh", refresh);
  const getIntervalMs = () => {
    const minutes = Number(
      vscode.workspace.getConfiguration("chatgptUsage").get("refreshIntervalMinutes", 10),
    );
    return Math.max(1, Number.isFinite(minutes) ? minutes : 10) * 60 * 1000;
  };
  let timer = setInterval(refresh, getIntervalMs());
  const configListener =
    typeof vscode.workspace.onDidChangeConfiguration === "function"
      ? vscode.workspace.onDidChangeConfiguration((event) => {
          if (typeof event?.affectsConfiguration === "function" && !event.affectsConfiguration("chatgptUsage")) {
            return;
          }
          clearInterval(timer);
          timer = setInterval(refresh, getIntervalMs());
          void refresh();
        })
      : { dispose() {} };
  context.subscriptions.push(status, output, command, configListener, {
    dispose: () => clearInterval(timer),
  });
  void refresh();
}

function deactivate() {}

module.exports = { activate, deactivate };
