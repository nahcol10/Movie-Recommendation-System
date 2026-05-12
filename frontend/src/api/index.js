const BASE = '/api';

export async function fetchHealth() {
  const res = await fetch(`${BASE}/health`);
  return res.json();
}

export async function fetchStats() {
  const res = await fetch(`${BASE}/stats`);
  return res.json();
}

export async function fetchMovies(query) {
  const res = await fetch(`${BASE}/movies?q=${encodeURIComponent(query)}`);
  return res.json();
}

export async function fetchRecommendations(title, topN = 10, strategy = 'hybrid') {
  const res = await fetch(`${BASE}/recommend`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, top_n: topN, strategy }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Recommendation failed');
  }
  return res.json();
}

export async function analyzeSentiment(text) {
  const res = await fetch(`${BASE}/sentiment`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Sentiment analysis failed');
  }
  return res.json();
}

export async function fetchGenres() {
  const res = await fetch(`${BASE}/genres`);
  return res.json();
}
