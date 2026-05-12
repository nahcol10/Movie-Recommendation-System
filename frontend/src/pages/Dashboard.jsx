import { useState, useEffect } from 'react'
import { Film, MessageSquare, BarChart3, Sparkles, TrendingUp, Activity } from 'lucide-react'
import { fetchStats, fetchHealth } from '../api'

export default function Dashboard({ full = false }) {
  const [stats, setStats] = useState(null)
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function load() {
      try {
        const [s, h] = await Promise.all([fetchStats(), fetchHealth()])
        setStats(s)
        setHealth(h)
      } catch (err) {
        console.error(err)
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  if (loading) return <div className="loading-spinner"><Activity size={20} /> Loading dashboard...</div>

  return (
    <div className="fade-in">
      <div className="hero">
        <h2>Movie Recommendation System</h2>
        <p>
          Content-based filtering with TF-IDF + cosine similarity, hybrid scoring with genre overlap,
          and NLP sentiment analysis on reviews.
        </p>
      </div>

      <div className="stats-grid">
        <div className="stat-card red">
          <div className="stat-icon"><Film size={22} /></div>
          <div className="card-title">Movies</div>
          <div className="card-value">{stats?.movies_count?.toLocaleString() ?? '-'}</div>
        </div>
        <div className="stat-card blue">
          <div className="stat-icon"><MessageSquare size={22} /></div>
          <div className="card-title">Reviews</div>
          <div className="card-value">{stats?.reviews_count?.toLocaleString() ?? '-'}</div>
        </div>
        <div className="stat-card green">
          <div className="stat-icon"><Sparkles size={22} /></div>
          <div className="card-title">Genres</div>
          <div className="card-value">{stats?.unique_genres ?? '-'}</div>
        </div>
        <div className="stat-card orange">
          <div className="stat-icon"><TrendingUp size={22} /></div>
          <div className="card-title">API Status</div>
          <div className="card-value" style={{ fontSize: '22px' }}>
            {health?.sentiment_loaded && health?.recommender_loaded ? 'All Systems Go' : 'Partial'}
          </div>
        </div>
      </div>

      {full && stats && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
          <div className="card">
            <div className="card-title">Model Performance</div>
            {stats.model_metrics?.length > 0 ? (
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.model_metrics.map((m, i) => (
                    <tr key={i}>
                      <td style={{ fontWeight: 600 }}>{m.model}</td>
                      <td><span className={`metric-badge ${m.accuracy > 0.98 ? 'high' : 'medium'}`}>{(m.accuracy * 100).toFixed(1)}%</span></td>
                      <td><span className={`metric-badge ${m.precision > 0.98 ? 'high' : 'medium'}`}>{(m.precision * 100).toFixed(1)}%</span></td>
                      <td><span className={`metric-badge ${m.recall > 0.98 ? 'high' : 'medium'}`}>{(m.recall * 100).toFixed(1)}%</span></td>
                      <td><span className={`metric-badge ${m.f1 > 0.98 ? 'high' : 'medium'}`}>{(m.f1 * 100).toFixed(1)}%</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p style={{ color: 'var(--text-muted)', marginTop: 12 }}>No metrics available. Run training first.</p>
            )}
          </div>

          <div className="card">
            <div className="card-title">Top Genres</div>
            <GenreChart genres={stats.genres?.slice(0, 16)} />
          </div>
        </div>
      )}
    </div>
  )
}

function GenreChart({ genres }) {
  if (!genres?.length) return null
  const max = genres[0]?.count || 1
  return (
    <div className="genre-chart">
      {genres.map((g) => (
        <div className="genre-bar" key={g}>
          <span className="name">{g.genre}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(g.count / max) * 100}%` }} />
          </div>
          <span className="count">{g.count}</span>
        </div>
      ))}
    </div>
  )
}
