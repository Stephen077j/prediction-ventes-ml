import { useEffect, useState } from 'react'
import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid,
} from 'recharts'

const fmtAr = (n) => new Intl.NumberFormat('fr-FR').format(Math.round(n)) + ' Ar'

export default function App() {
  const [nbJours, setNbJours] = useState(14)
  const [promotion, setPromotion] = useState(false)
  const [data, setData] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/metrics').then(r => r.json()).then(setMetrics).catch(() => {})
  }, [])

  useEffect(() => {
    const dateDebut = new Date(Date.now() + 86400000).toISOString().slice(0, 10)
    fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ date_debut: dateDebut, nb_jours: nbJours, promotion }),
    })
      .then(r => { if (!r.ok) throw new Error('API indisponible'); return r.json() })
      .then(d => { setData(d); setError(null) })
      .catch(e => setError(e.message))
  }, [nbJours, promotion])

  const chartData = data?.previsions.map(p => ({
    date: p.date.slice(5),
    ventes: p.ventes_prevues_ar,
  }))

  return (
    <div style={{ maxWidth: 960, margin: '0 auto', padding: 24 }}>
      <h1 style={{ fontSize: 26, marginBottom: 4 }}>🔮 Prédiction des ventes</h1>
      <p style={{ color: '#94a3b8', marginBottom: 24 }}>
        Prévisions générées par Machine Learning (Gradient Boosting)
        {metrics && ` — précision R² ${metrics.resultats?.gradient_boosting?.r2}`}
      </p>

      <div style={{ display: 'flex', gap: 16, marginBottom: 24, flexWrap: 'wrap' }}>
        <label style={{ background: '#1e293b', borderRadius: 12, padding: '10px 16px' }}>
          Horizon :{' '}
          <select value={nbJours} onChange={e => setNbJours(+e.target.value)}
            style={{ background: '#334155', color: '#fff', border: 'none', borderRadius: 6, padding: 4 }}>
            <option value={7}>7 jours</option>
            <option value={14}>14 jours</option>
            <option value={30}>30 jours</option>
          </select>
        </label>
        <label style={{ background: '#1e293b', borderRadius: 12, padding: '10px 16px', cursor: 'pointer' }}>
          <input type="checkbox" checked={promotion} onChange={e => setPromotion(e.target.checked)} />
          {' '}Promotion prévue
        </label>
        {data && (
          <div style={{ background: '#065f46', borderRadius: 12, padding: '10px 16px', fontWeight: 700 }}>
            Total prévu : {fmtAr(data.total_periode_ar)}
          </div>
        )}
      </div>

      {error && <p style={{ color: '#f87171' }}>⚠️ {error} — lancez l'API : uvicorn api.main:app</p>}

      {chartData && (
        <div style={{ background: '#1e293b', borderRadius: 16, padding: 16 }}>
          <ResponsiveContainer width="100%" height={360}>
            <AreaChart data={chartData}>
              <defs>
                <linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#34d399" stopOpacity={0.7} />
                  <stop offset="100%" stopColor="#34d399" stopOpacity={0.05} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
              <XAxis dataKey="date" stroke="#94a3b8" />
              <YAxis stroke="#94a3b8" tickFormatter={n => `${Math.round(n / 1000)}k`} />
              <Tooltip
                formatter={v => [fmtAr(v), 'Ventes prévues']}
                contentStyle={{ background: '#0f172a', border: '1px solid #334155', borderRadius: 8 }}
              />
              <Area type="monotone" dataKey="ventes" stroke="#34d399" fill="url(#g)" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  )
}
