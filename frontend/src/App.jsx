import { Routes, Route, NavLink } from 'react-router-dom'
import { Home, Search, MessageSquare, BarChart3, Film, Sparkles } from 'lucide-react'
import Dashboard from './pages/Dashboard'
import Recommend from './pages/Recommend'
import Sentiment from './pages/Sentiment'
import './App.css'

const NAV = [
  { path: '/', label: 'Dashboard', icon: Home },
  { path: '/recommend', label: 'Recommend', icon: Search },
  { path: '/sentiment', label: 'Sentiment', icon: MessageSquare },
]

export default function App() {
  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-logo">
          <div className="logo-icon"><Film size={20} /></div>
          <div>
            <h1>MovieRec</h1>
            <span>ML Recommendation</span>
          </div>
        </div>

        <nav className="nav-links">
          {NAV.map(({ path, label, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={18} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          Movie Recommender v1.0
        </div>
      </aside>

      <main className="main-content">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/recommend" element={<Recommend />} />
          <Route path="/sentiment" element={<Sentiment />} />
        </Routes>
      </main>
    </div>
  )
}

function AnalyticsPage() {
  return <Dashboard full />
}
