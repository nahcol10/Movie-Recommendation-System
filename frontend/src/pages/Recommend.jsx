import { useState, useEffect, useRef } from 'react'
import { Search, Star, Tag, TrendingUp, Sparkles } from 'lucide-react'
import { fetchMovies, fetchRecommendations } from '../api'

const STRATEGIES = [
  { key: 'hybrid', label: 'Hybrid', desc: 'Content + Genre' },
  { key: 'content', label: 'Content', desc: 'TF-IDF Similarity' },
  { key: 'genre', label: 'Genre', desc: 'Genre Overlap' },
]

export default function Recommend() {
  const [query, setQuery] = useState('')
  const [suggestions, setSuggestions] = useState([])
  const [showSugg, setShowSugg] = useState(false)
  const [strategy, setStrategy] = useState('hybrid')
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const debounceRef = useRef(null)

  useEffect(() => {
    if (query.length < 2) {
      setSuggestions([])
      setShowSugg(false)
      return
    }
    clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(async () => {
      try {
        const data = await fetchMovies(query)
        setSuggestions(data.titles || [])
        setShowSugg(true)
      } catch {}
    }, 250)
    return () => clearTimeout(debounceRef.current)
  }, [query])

  const handleSearch = async (title) => {
    const searchTitle = title || query
    if (!searchTitle.trim()) return
    setQuery(searchTitle)
    setShowSugg(false)
    setLoading(true)
    setError(null)
    try {
      const data = await fetchRecommendations(searchTitle, 10, strategy)
      setResults(data)
    } catch (err) {
      setError(err.message)
      setResults(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fade-in">
      <div className="page-header">
        <h2>Movie Recommendations</h2>
        <p>Discover movies similar to your favorites using content-based filtering with hybrid scoring</p>
      </div>

      <div className="search-section">
        <div className="search-box">
          <Search className="search-icon" />
          <input
            type="text"
            placeholder="Search for a movie..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            onFocus={() => suggestions.length > 0 && setShowSugg(true)}
            onBlur={() => setTimeout(() => setShowSugg(false), 200)}
          />
          {showSugg && suggestions.length > 0 && (
            <div className="autocomplete-list">
              {suggestions.map((t) => (
                <div key={t} className="autocomplete-item" onMouseDown={() => handleSearch(t)}>
                  {t}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="strategy-selector">
          {STRATEGIES.map((s) => (
            <button
              key={s.key}
              className={`strategy-btn ${strategy === s.key ? 'active' : ''}`}
              onClick={() => setStrategy(s.key)}
              title={s.desc}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {loading && <div className="loading-spinner"><Sparkles size={20} /> Finding recommendations...</div>}

      {error && <div className="error-msg">{error}</div>}

      {results && (
        <div style={{ marginBottom: 16, color: 'var(--text-secondary)', fontSize: 14 }}>
          Showing results for <strong style={{ color: 'var(--text-primary)' }}>{results.matched}</strong>
          {' '}using <strong style={{ color: 'var(--accent-light)' }}>{results.strategy}</strong> strategy
        </div>
      )}

      {results && (
        <div className="rec-grid">
          {results.recommendations.map((rec, i) => (
            <RecCard key={rec.title} rec={rec} rank={i + 1} />
          ))}
        </div>
      )}
    </div>
  )
}

function RecCard({ rec, rank }) {
  const pct = Math.round(rec.score * 100)
  const level = pct >= 40 ? 'high' : pct >= 25 ? 'medium' : 'low'
  return (
    <div className="rec-card fade-in" style={{ animationDelay: `${rank * 0.05}s` }}>
      <div className="rank">{rank}</div>
      <div className="title">{rec.title}</div>
      <div className="meta">
        <div className="meta-item"><Star size={14} /> {rec.similarity.toFixed(3)}</div>
        <div className="meta-item"><TrendingUp size={14} /> {rec.genre_overlap.toFixed(2)}</div>
      </div>
      <div className="genre-tags">
        {rec.genres.map((g) => <span className="genre-tag" key={g}>{g}</span>)}
      </div>
      <div className="score-bar">
        <div className={`fill ${level}`} style={{ width: `${Math.min(pct * 2, 100)}%` }} />
      </div>
      <div className="reason">{rec.reason}</div>
    </div>
  )
}
