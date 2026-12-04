const DEFAULT_API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1"

function unreachableError(baseUrl, path, cause) {
  const hint =
    `Backend unreachable at ${baseUrl}${path}. ` +
    "Is the server running? Start it with: venv/bin/python -m uvicorn backend.app.main:app --port 8000"
  const err = new Error(cause?.message === "Failed to fetch" ? hint : `${hint} (${cause?.message || "network error"})`)
  err.cause = cause
  return err
}

async function request(baseUrl, path, body) {
  let response
  try {
    response = await fetch(`${baseUrl}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    })
  } catch (cause) {
    throw unreachableError(baseUrl, path, cause)
  }

  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed with status ${response.status}`)
  }

  return response.json()
}

async function getJson(baseUrl, path) {
  let response
  try {
    response = await fetch(`${baseUrl}${path}`)
  } catch (cause) {
    throw unreachableError(baseUrl, path, cause)
  }

  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed with status ${response.status}`)
  }

  return response.json()
}

export function createRagClient(baseUrl = DEFAULT_API_BASE_URL) {
  return {
    baseUrl,
    chat: (payload) => request(baseUrl, "/chat", payload),
    rewrite: (query) => request(baseUrl, "/rewrite", { query }),
    retrieval: (query, topK) => request(baseUrl, "/retrieval", { query, top_k: topK }),
    compare: (query, topK, candidateK) =>
      request(baseUrl, "/compare", { query, top_k: topK, candidate_k: candidateK }),
    health: () => getJson(baseUrl, "/health"),
  }
}

export { DEFAULT_API_BASE_URL }
