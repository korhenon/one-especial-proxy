const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const extensionSource = fs.readFileSync(path.join(__dirname, "extension.js"), "utf8");
const usage = {
  primary_window: { used_percent: 37, limit_window_seconds: 18000 },
};

function activateExtension(options = {}) {
  const {
    configJson = JSON.stringify({ port: 8317, api_keys: ["test-key"] }),
    gatewayConfigPath = "/test/config.json",
  } = options;
  const requests = [];
  const status = { show() {}, dispose() {} };
  const output = { lines: [], appendLine(line) { this.lines.push(line); }, dispose() {} };
  let refresh;
  const vscode = {
    workspace: {
      getConfiguration: () => ({
        get: (key, fallback) => (key === "gatewayConfigPath" ? gatewayConfigPath : fallback),
      }),
    },
    window: {
      createOutputChannel: () => output,
      createStatusBarItem: () => status,
    },
    StatusBarAlignment: { Right: 2 },
    commands: {
      registerCommand: (name, callback) => {
        assert.equal(name, "chatgptUsage.refresh");
        refresh = callback;
        return { dispose() {} };
      },
    },
  };
  const mocks = {
    vscode,
    "node:fs": { readFileSync: () => configJson },
    "node:http": {
      get: (options, onResponse) => {
        const request = new EventEmitter();
        request.destroy = (error) => request.emit("error", error);
        requests.push({ request, options, onResponse });
        return request;
      },
    },
  };
  const module = { exports: {} };
  vm.runInNewContext(extensionSource, {
    require: (name) => mocks[name] || require(name),
    module,
    Buffer,
    Error,
    setInterval: () => 1,
    clearInterval() {},
  }, { filename: "extension.js" });
  module.exports.activate({ subscriptions: [] });

  function respond(index = requests.length - 1) {
    const response = new EventEmitter();
    response.statusCode = 200;
    requests[index].onResponse(response);
    return response;
  }

  return { requests, status, output, refresh, respond };
}

function finishResponse(response, data = usage) {
  response.emit("data", Buffer.from(JSON.stringify(data)));
  response.emit("end");
}

async function assertRefreshRecovers(extension, expectedError) {
  // Allow the refresh started by activate() to settle after the failure.
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.status.text, "$(warning) GPT usage unavailable");
  assert.match(extension.status.tooltip, expectedError);
  assert.equal(extension.output.lines.length, 1);

  const retry = extension.refresh();
  assert.equal(extension.requests.length, 2, "failure must release refreshInProgress");
  finishResponse(extension.respond());
  await retry;
  assert.equal(extension.status.text, "GPT 5h 37%");
  assert.equal(extension.output.lines.length, 2);
}

test("successful usage response updates the status bar", async () => {
  const extension = activateExtension();
  assert.equal(extension.requests[0].options.path, "/v1/usage");
  assert.equal(extension.requests[0].options.headers["x-api-key"], "test-key");
  finishResponse(extension.respond());
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.status.text, "GPT 5h 37%");
});

test("response error rejects the refresh and allows a retry", async () => {
  const extension = activateExtension();
  const response = extension.respond();
  response.emit("data", Buffer.from('{"primary_window":'));
  response.emit("error", new Error("connection reset during response"));
  await assertRefreshRecovers(extension, /connection reset during response/);
});

test("aborted response rejects once even when followed by a response error", async () => {
  const extension = activateExtension();
  const response = extension.respond();
  response.emit("data", Buffer.from(JSON.stringify(usage)));
  response.emit("aborted");
  response.emit("error", new Error("connection reset"));
  response.emit("end");
  await assertRefreshRecovers(extension, /Usage response was aborted/);
});

test("request error allows a retry", async () => {
  const extension = activateExtension();
  extension.requests[0].request.emit("error", new Error("connection refused"));
  await assertRefreshRecovers(extension, /connection refused/);
});

test("request timeout allows a retry", async () => {
  const extension = activateExtension();
  extension.requests[0].request.emit("timeout");
  await assertRefreshRecovers(extension, /Usage request timed out/);
});

test("oversized response allows a retry", async () => {
  const extension = activateExtension();
  const response = extension.respond();
  response.emit("data", Buffer.alloc(1024 * 1024 + 1));
  response.emit("aborted");
  response.emit("error", new Error("connection reset"));
  await assertRefreshRecovers(extension, /Usage response exceeds 1 MiB/);
});

test("defaults port to 8317 when omitted in config.json", async () => {
  const extension = activateExtension({ configJson: JSON.stringify({ api_keys: ["test-key"] }) });
  assert.equal(extension.requests[0].options.port, 8317);
  assert.equal(extension.requests[0].options.hostname, "127.0.0.1");
  finishResponse(extension.respond());
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.status.text, "GPT 5h 37%");
});

test("supports ::1 IPv6 loopback host", async () => {
  const extension = activateExtension({
    configJson: JSON.stringify({ host: "::1", port: 8317 }),
  });
  assert.equal(extension.requests[0].options.hostname, "::1");
  finishResponse(extension.respond());
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.status.text, "GPT 5h 37%");
});

test("rejects non-loopback gateway host", async () => {
  const extension = activateExtension({
    configJson: JSON.stringify({ host: "0.0.0.0", port: 8317 }),
  });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.requests.length, 0);
  assert.equal(extension.status.text, "$(warning) GPT usage unavailable");
  assert.match(extension.status.tooltip, /loopback/);
});

test("rejects missing or empty gatewayConfigPath", async () => {
  const extension = activateExtension({ gatewayConfigPath: "" });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(extension.requests.length, 0);
  assert.equal(extension.status.text, "$(warning) GPT usage unavailable");
  assert.match(extension.status.tooltip, /gatewayConfigPath/);
});
