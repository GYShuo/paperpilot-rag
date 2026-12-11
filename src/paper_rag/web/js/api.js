export function formatRetryAfterMessage(retryAfter) {
  const raw = retryAfter == null ? "" : String(retryAfter).trim();
  if (!raw) return "模型服务达到请求限额，请稍后重试。";
  const now = Date.now();
  const retryAt = /^\d{1,10}$/.test(raw)
    ? now + Number(raw) * 1000
    : Date.parse(raw);
  if (retryAt > now) {
    const time = new Date(retryAt).toLocaleString("zh-CN", {
      month: "numeric",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
    return `模型服务达到请求限额，${time} 后可重试。`;
  }
  return "模型服务达到请求限额，请稍后重试。";
}

export async function request(path, options) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const errorCode = response.headers?.get?.("X-PaperPilot-Error") ?? null;
    if (response.status === 429) {
      const retryAfter = response.headers.get("Retry-After");
      const message = formatRetryAfterMessage(retryAfter);
      if (retryAfter) {
        throw Object.assign(new Error(message), { status: 429, code: errorCode });
      }
    }
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).filter(Boolean).join("，")
      : typeof detail === "string" ? detail : "";
    throw Object.assign(
      new Error(message || `请求失败（${response.status}）`),
      { status: response.status, code: errorCode },
    );
  }
  if (data === null) throw new Error("服务返回了无法读取的数据");
  return data;
}

export function parseSseFrame(rawFrame) {
  let eventName = "message";
  const dataLines = [];
  for (const line of rawFrame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
    }
  }
  if (!dataLines.length) return null;
  return { event: eventName, data: dataLines.join("\n") };
}

export async function consumeAskStream(response, onStage, onDelta = null) {
  let terminalResult = null;

  const processFrame = (rawFrame) => {
    const parsed = parseSseFrame(rawFrame);
    if (!parsed) return;
    let payload = null;
    try {
      payload = JSON.parse(parsed.data);
    } catch {
      payload = null;
    }
    if (parsed.event === "stage" && payload?.stage) {
      onStage?.(payload.stage);
    } else if (parsed.event === "delta" && payload) {
      onDelta?.(payload);
    } else if (parsed.event === "result" && payload) {
      terminalResult = payload;
    } else if (parsed.event === "error") {
      if (payload?.status === 429) {
        throw Object.assign(
          new Error(formatRetryAfterMessage(payload.retry_after)),
          { status: 429, code: payload?.code ?? null },
        );
      }
      throw Object.assign(
        new Error(payload?.detail || "模型服务调用失败，请稍后重试。"),
        { status: payload?.status, code: payload?.code ?? null },
      );
    }
  };

  if (!response.body || typeof response.body.getReader !== "function") {
    const text = (await response.text()).replaceAll("\r\n", "\n").replaceAll("\r", "\n");
    for (const chunk of text.split("\n\n")) {
      if (chunk.trim()) processFrame(chunk);
    }
    if (!terminalResult) {
      throw new Error("连接意外中断，未收到完整回答。");
    }
    return terminalResult;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const drainFrames = () => {
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (frame.trim()) processFrame(frame);
      boundary = buffer.indexOf("\n\n");
    }
  };
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer = (buffer + decoder.decode()).replaceAll("\r\n", "\n").replaceAll("\r", "\n");
      break;
    }
    buffer = (buffer + decoder.decode(value, { stream: true })).replaceAll("\r\n", "\n");
    drainFrames();
  }
  drainFrames();
  const tail = buffer.trim();
  if (tail) processFrame(tail);
  if (!terminalResult) {
    throw new Error("连接意外中断，未收到完整回答。");
  }
  return terminalResult;
}
