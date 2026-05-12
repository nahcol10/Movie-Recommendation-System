import { useState } from 'react'
import { Send, ThumbsUp, ThumbsDown, Sparkles } from 'lucide-react'
import { analyzeSentiment } from '../api'

const EXAMPLES = [
  'This movie was absolutely incredible, best film of the year!',
  'Terrible acting and a boring storyline. Total waste of time.',
  'A masterpiece of cinema with outstanding performances.',
  'I fell asleep halfway through. Very disappointing.',
]

export default function Sentiment() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleAnalyze = async () => {
    if (!text.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const data = await analyzeSentiment(text)
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="fade-in">
      <div className="page-header">
        <h2>Sentiment Analysis</h2>
        <p>Analyze the sentiment of movie reviews using NLP with TF-IDF + SVC</p>
      </div>

      <div className="sentiment-input-area">
        <textarea
          placeholder="Enter a movie review to analyze its sentiment..."
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && e.metaKey && handleAnalyze()}
        />

        <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
          <button className="analyze-btn" onClick={handleAnalyze} disabled={loading || !text.trim()}>
            <Send size={16} />
            {loading ? 'Analyzing...' : 'Analyze Sentiment'}
          </button>

          <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>Try:</span>
          {EXAMPLES.map((ex, i) => (
            <button
              key={i}
              style={{
                padding: '6px 14px',
                borderRadius: 8,
                border: '1px solid var(--border)',
                background: 'var(--bg-card)',
                color: 'var(--text-secondary)',
                fontSize: 12,
                cursor: 'pointer',
                fontFamily: 'inherit',
              }}
              onClick={() => setText(ex)}
            >
              {i + 1}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="error-msg" style={{ marginTop: 24 }}>{error}</div>}

      {result && (
        <div className={`sentiment-result ${result.sentiment} fade-in`}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
            {result.sentiment === 'positive'
              ? <ThumbsUp size={32} color="#22c55e" />
              : <ThumbsDown size={32} color="#ef4444" />}
            <div className="label">{result.sentiment}</div>
          </div>
          <div className="confidence">
            Confidence: {(result.confidence * 100).toFixed(1)}%
          </div>
          <div className="confidence-bar">
            <div className="fill" style={{ width: `${result.confidence * 100}%` }} />
          </div>
          <div style={{ marginTop: 16, fontSize: 13, color: 'var(--text-muted)' }}>
            "{result.text}"
          </div>
        </div>
      )}
    </div>
  )
}
