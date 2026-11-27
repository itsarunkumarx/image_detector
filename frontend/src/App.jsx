import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  FileText,
  History,
  Image as ImageIcon,
  Info,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from 'lucide-react'

const API_BASE = import.meta.env.VITE_API_BASE || ''

const CATEGORY_META = [
  { key: 'original', label: 'Original Photograph', color: 'bg-emerald-500' },
  { key: 'ai_generated', label: 'AI-Generated / Synthetic', color: 'bg-indigo-500' },
  { key: 'face_swapped', label: 'Face-Swapped', color: 'bg-rose-500' },
  { key: 'manipulated', label: 'Manipulated / Edited', color: 'bg-amber-500' },
]

function verdictBadgeClass(verdict = '') {
  const v = verdict.toLowerCase()
  if (v.includes('original')) return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  if (v.includes('inconclusive')) return 'bg-slate-700/60 text-slate-200 border-slate-500/40'
  return 'bg-amber-500/15 text-amber-300 border-amber-500/40'
}

export default function App() {
  const [activeTab, setActiveTab] = useState('analyze')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [visualMode, setVisualMode] = useState('anomaly')
  const [history, setHistory] = useState([])
  const [datasets, setDatasets] = useState([])
  const [modelInfo, setModelInfo] = useState(null)
  const [cyberData, setCyberData] = useState(null)
  const [checkedItems, setCheckedItems] = useState({})

  useEffect(() => {
    fetch(`${API_BASE}/api/model-info`).then((r) => r.json()).then(setModelInfo).catch(() => {})
    fetch(`${API_BASE}/api/datasets`).then((r) => r.json()).then((d) => setDatasets(d.datasets || [])).catch(() => {})
    fetch(`${API_BASE}/api/cybercrime-resources`).then((r) => r.json()).then(setCyberData).catch(() => {})
    refreshHistory()
  }, [])

  const refreshHistory = () => {
    fetch(`${API_BASE}/api/history?limit=20`)
      .then((r) => r.json())
      .then((d) => setHistory(d.items || []))
      .catch(() => {})
  }

  const handleFilePick = (file) => {
    if (!file) return
    setError('')
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  const handleDrop = (e) => {
    e.preventDefault()
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFilePick(e.dataTransfer.files[0])
    }
  }

  const runAnalysis = async () => {
    if (!selectedFile) return
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', selectedFile)
      const res = await fetch(`${API_BASE}/api/analyze`, { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Analysis failed.')
      setResult(data)
      setVisualMode(data.classification?.gradcam_heatmap_b64 ? 'gradcam' : 'anomaly')
      refreshHistory()
    } catch (err) {
      setError(err.message || 'Unable to reach backend API.')
    } finally {
      setLoading(false)
    }
  }

  const downloadChecklistTxt = () => {
    if (!cyberData) return
    const lines = [
      'VERITAS EVIDENCE PRESERVATION CHECKLIST',
      '=======================================',
      ...cyberData.evidence_preservation_checklist.map(
        (item) => `[${checkedItems[item.id] ? 'x' : ' '}] ${item.title}: ${item.detail}`
      ),
      '',
      'OFFICIAL REPORTING RESOURCES:',
      ...cyberData.official_links.map((l) => `- ${l.name}: ${l.url}`),
    ]
    const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'evidence-preservation-checklist.txt'
    a.click()
  }

  const activeVisualB64 = (() => {
    if (!result) return null
    const v = result.visuals || {}
    if (visualMode === 'gradcam') return result.classification?.gradcam_heatmap_b64 || v.anomaly_heatmap_b64
    if (visualMode === 'original') return v.original_preview_b64
    if (visualMode === 'ela') return v.ela_heatmap_b64
    if (visualMode === 'noise') return v.noise_overlay_b64
    if (visualMode === 'fft') return v.fft_spectrum_b64
    if (visualMode === 'face') return v.face_preview_b64
    return v.anomaly_heatmap_b64
  })()

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <ShieldCheck className="w-7 h-7 text-blue-400" />
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">Veritas Image Forensics</h1>
              <p className="text-xs text-slate-400">Multi-Label Manipulation Detection, Compliance &amp; Victim Support</p>
            </div>
          </div>

          <nav className="flex flex-wrap gap-2 text-sm">
            {[
              { id: 'analyze', label: 'Forensic Analyzer', icon: ImageIcon },
              { id: 'cybercrime', label: 'Abuse & Cybercrime Help', icon: ShieldAlert },
              { id: 'history', label: 'History', icon: History },
              { id: 'transparency', label: 'Model & Datasets', icon: Database },
            ].map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border transition ${
                  activeTab === id
                    ? 'bg-blue-600 border-blue-500 text-white'
                    : 'bg-slate-900 border-slate-800 text-slate-300 hover:border-slate-700'
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-8">
        {activeTab === 'analyze' && (
          <div className="space-y-8">
            <section
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              className="rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-6 md:p-8"
            >
              <div className="flex flex-col md:flex-row items-center gap-6">
                <div className="flex-1 space-y-3">
                  <h2 className="text-xl font-semibold text-white">Upload an image for multi-label forensic screening</h2>
                  <p className="text-sm text-slate-400">
                    Supports JPEG, PNG, and WebP up to 10 MB. Uploaded images are processed ephemerally and deleted immediately—never stored permanently by default.
                  </p>
                  <div className="flex flex-wrap items-center gap-3 pt-1">
                    <label className="cursor-pointer inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-sm font-medium">
                      <Upload className="w-4 h-4 text-blue-400" />
                      Choose Image
                      <input
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        className="hidden"
                        onChange={(e) => handleFilePick(e.target.files?.[0])}
                      />
                    </label>
                    <button
                      onClick={runAnalysis}
                      disabled={!selectedFile || loading}
                      className="px-5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-sm font-semibold text-white transition"
                    >
                      {loading ? 'Analyzing Image...' : 'Run Forensic Analysis'}
                    </button>
                  </div>
                  {error && (
                    <div className="mt-3 p-3 rounded-lg bg-rose-950/60 border border-rose-700 text-rose-200 text-sm flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      {error}
                    </div>
                  )}
                </div>

                {previewUrl && (
                  <div className="w-full md:w-56 shrink-0">
                    <img
                      src={previewUrl}
                      alt="Upload preview"
                      className="w-full h-40 object-contain rounded-xl bg-slate-950 border border-slate-800"
                    />
                    <p className="text-xs text-slate-400 mt-1.5 truncate text-center">{selectedFile?.name}</p>
                  </div>
                )}
              </div>
            </section>

            {result && (
              <div className="space-y-6">
                {/* Summary & Verdict Banner */}
                <section className="rounded-2xl bg-slate-900 border border-slate-800 p-6 flex flex-wrap items-center justify-between gap-4">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${verdictBadgeClass(result.classification.verdict)}`}>
                        {result.classification.verdict}
                      </span>
                      <span className="text-xs font-mono text-slate-400">Case ID: {result.analysis_id}</span>
                      <span className="text-xs font-mono text-slate-400">Mode: {result.classification.inference_mode}</span>
                    </div>
                    <p className="text-sm text-slate-300 pt-1">
                      {result.image_summary.filename} · {result.image_summary.width}×{result.image_summary.height}px · {result.image_summary.format} · Uncertainty: {(result.classification.uncertainty_score * 100).toFixed(1)}%
                    </p>
                  </div>

                  <a
                    href={`${API_BASE}/api/report/${result.analysis_id}/pdf`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold"
                  >
                    <Download className="w-4 h-4" />
                    Download PDF Report
                  </a>
                </section>

                {/* Overlapping Multi-Label Scores + Visual Evidence */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <section className="lg:col-span-5 rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-5">
                    <div>
                      <h3 className="text-base font-semibold text-white">Overlapping Multi-Label Scores</h3>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Categories are independent (not forced to sum to 100%) because a face-swapped or AI-edited image is also manipulated.
                      </p>
                    </div>

                    <div className="space-y-4">
                      {CATEGORY_META.map(({ key, label, color }) => {
                        const pct = Math.round((result.classification.category_scores[key] || 0) * 1000) / 10
                        return (
                          <div key={key}>
                            <div className="flex justify-between text-sm mb-1">
                              <span className="text-slate-200">{label}</span>
                              <span className="font-mono text-slate-100">{pct.toFixed(1)}%</span>
                            </div>
                            <div className="h-2.5 bg-slate-800 rounded-full overflow-hidden">
                              <div className={`h-full ${color}`} style={{ width: `${Math.min(pct, 100)}%` }} />
                            </div>
                          </div>
                        )
                      })}
                    </div>

                    {result.classification.forensic_warnings?.length > 0 && (
                      <div className="p-3.5 rounded-xl bg-amber-950/50 border border-amber-700/50 text-amber-200 text-xs space-y-1">
                        <div className="font-semibold flex items-center gap-1.5">
                          <AlertTriangle className="w-4 h-4" /> Forensic Quality Warnings
                        </div>
                        {result.classification.forensic_warnings.map((w, i) => (
                          <p key={i}>• {w}</p>
                        ))}
                      </div>
                    )}

                    <div className="pt-2 border-t border-slate-800 space-y-2">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Technical Reasoning</h4>
                      <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
                        {result.classification.reasoning.map((r, i) => (
                          <li key={i}>{r}</li>
                        ))}
                      </ul>
                    </div>
                  </section>

                  <section className="lg:col-span-7 rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-base font-semibold text-white">Explainable Forensic Visualizations</h3>
                      <div className="flex flex-wrap gap-1.5 text-xs">
                        {[
                          { id: 'anomaly', label: 'Anomaly Map' },
                          { id: 'original', label: 'Original' },
                          { id: 'ela', label: 'ELA' },
                          { id: 'noise', label: 'Noise Residual' },
                          { id: 'fft', label: '2D FFT' },
                          ...(result.visuals?.face_preview_b64 ? [{ id: 'face', label: 'Face Crop' }] : []),
                        ].map((m) => (
                          <button
                            key={m.id}
                            onClick={() => setVisualMode(m.id)}
                            className={`px-2.5 py-1 rounded-md border ${
                              visualMode === m.id
                                ? 'bg-blue-600 border-blue-500 text-white'
                                : 'bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700'
                            }`}
                          >
                            {m.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="rounded-xl bg-slate-950 border border-slate-800 p-3 flex items-center justify-center min-h-[280px]">
                      {activeVisualB64 ? (
                        <img
                          src={`data:image/png;base64,${activeVisualB64}`}
                          alt={`Forensic view: ${visualMode}`}
                          className="max-h-80 object-contain rounded"
                        />
                      ) : (
                        <p className="text-sm text-slate-500">Visualization unavailable for this mode.</p>
                      )}
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="p-3 rounded-xl bg-slate-950 border border-slate-800">
                        <div className="font-semibold text-slate-200 mb-1">EXIF &amp; C2PA Compliance</div>
                        <p className="text-slate-400">EXIF Fields: {result.forensics.metadata.exif_field_count} · C2PA Marker: {result.forensics.metadata.c2pa_marker_detected ? 'Detected' : 'Not found'}</p>
                        <p className="text-slate-500 mt-1">{result.forensics.metadata.cannot_prove}</p>
                      </div>
                      <div className="p-3 rounded-xl bg-slate-950 border border-slate-800">
                        <div className="font-semibold text-slate-200 mb-1">Model Limitations</div>
                        <ul className="text-slate-400 space-y-1 list-disc pl-4">
                          {result.classification.limitations.slice(0, 2).map((l, i) => (
                            <li key={i}>{l}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </section>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'cybercrime' && cyberData && (
          <div className="space-y-6">
            <section className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-3">
              <div className="flex items-center gap-2 text-amber-300">
                <ShieldAlert className="w-5 h-5" />
                <h2 className="text-xl font-semibold text-white">Image-Based Abuse &amp; Cybercrime Assistance</h2>
              </div>
              <p className="text-sm text-slate-300">{cyberData.what_is_manipulation}</p>
              <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs text-slate-300 space-y-1">
                <div className="font-semibold text-white mb-1">Ethical Boundaries</div>
                {cyberData.ethical_guardrails.map((g, i) => (
                  <p key={i}>• {g}</p>
                ))}
              </div>
            </section>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <section className="lg:col-span-7 rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-base font-semibold text-white">Evidence Preservation Checklist</h3>
                  <button
                    onClick={downloadChecklistTxt}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium"
                  >
                    <FileText className="w-3.5 h-3.5" /> Export Checklist
                  </button>
                </div>
                <div className="space-y-3">
                  {cyberData.evidence_preservation_checklist.map((item) => (
                    <label
                      key={item.id}
                      className="flex items-start gap-3 p-3.5 rounded-xl bg-slate-950 border border-slate-800 cursor-pointer hover:border-slate-700"
                    >
                      <input
                        type="checkbox"
                        checked={!!checkedItems[item.id]}
                        onChange={() =>
                          setCheckedItems((prev) => ({ ...prev, [item.id]: !prev[item.id] }))
                        }
                        className="mt-1 accent-blue-500"
                      />
                      <div>
                        <div className="text-sm font-medium text-white">{item.title}</div>
                        <p className="text-xs text-slate-400 mt-0.5">{item.detail}</p>
                      </div>
                    </label>
                  ))}
                </div>
              </section>

              <section className="lg:col-span-5 space-y-6">
                <div className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-3">
                  <h3 className="text-base font-semibold text-white">Official Complaint &amp; Takedown Portals</h3>
                  {cyberData.official_links.map((link, i) => (
                    <a
                      key={i}
                      href={link.url}
                      target="_blank"
                      rel="noreferrer"
                      className="block p-3.5 rounded-xl bg-slate-950 border border-slate-800 hover:border-blue-500/60 transition"
                    >
                      <div className="text-sm font-semibold text-blue-400">{link.name}</div>
                      <p className="text-xs text-slate-400 mt-1">{link.description}</p>
                    </a>
                  ))}
                </div>

                <div className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-2">
                  <h3 className="text-base font-semibold text-white">Immediate Safety Steps</h3>
                  <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4">
                    {cyberData.immediate_safety_steps.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ul>
                </div>
              </section>
            </div>
          </div>
        )}

        {activeTab === 'history' && (
          <section className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-4">
            <h2 className="text-lg font-semibold text-white">Recent Metadata-Only Analysis History</h2>
            <p className="text-xs text-slate-400">Raw uploaded images are never stored in the database. Only case metadata, hashes, and scores are retained.</p>
            {history.length === 0 ? (
              <p className="text-sm text-slate-500 py-8 text-center">No analyses recorded yet.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="text-xs text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-4">Case ID</th>
                      <th className="py-2 pr-4">Filename</th>
                      <th className="py-2 pr-4">Verdict</th>
                      <th className="py-2 pr-4">Timestamp</th>
                      <th className="py-2">Report</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 text-slate-300">
                    {history.map((item) => (
                      <tr key={item.analysis_id}>
                        <td className="py-3 pr-4 font-mono text-xs">{item.analysis_id}</td>
                        <td className="py-3 pr-4">{item.image_summary.filename}</td>
                        <td className="py-3 pr-4">
                          <span className={`px-2 py-0.5 rounded-full text-xs border ${verdictBadgeClass(item.classification.verdict)}`}>
                            {item.classification.verdict}
                          </span>
                        </td>
                        <td className="py-3 pr-4 text-xs text-slate-400">{item.analysis_timestamp}</td>
                        <td className="py-3">
                          <a
                            href={`${API_BASE}/api/report/${item.analysis_id}/pdf`}
                            target="_blank"
                            rel="noreferrer"
                            className="text-xs text-blue-400 hover:underline"
                          >
                            PDF
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {activeTab === 'transparency' && (
          <div className="space-y-6">
            {modelInfo && (
              <section className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-2">
                <div className="flex items-center gap-2 text-blue-400">
                  <Info className="w-5 h-5" />
                  <h2 className="text-lg font-semibold text-white">Active Inference Configuration</h2>
                </div>
                <p className="text-sm text-slate-300">
                  Version <span className="font-mono">{modelInfo.model_version}</span> · Mode:{' '}
                  <span className="font-mono text-blue-300">{modelInfo.inference_mode}</span> · PyTorch Weights Loaded:{' '}
                  <span className="font-mono">{modelInfo.weights_loaded ? 'Yes' : 'No (Forensic Signal Fusion active)'}</span>
                </p>
                <p className="text-xs text-slate-400">{modelInfo.explainability}</p>
              </section>
            )}

            <section className="rounded-2xl bg-slate-900 border border-slate-800 p-6 space-y-4">
              <h2 className="text-lg font-semibold text-white">Verified Dataset Documentation Module</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {datasets.map((ds, i) => (
                  <div key={i} className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5">
                    <a
                      href={ds.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-sm font-semibold text-blue-400 hover:underline"
                    >
                      {ds.name}
                    </a>
                    <p className="text-xs text-slate-300"><strong>Scale:</strong> {ds.verified_size}</p>
                    <p className="text-xs text-slate-400"><strong>License:</strong> {ds.license_info}</p>
                    <p className="text-xs text-slate-400"><strong>Limitations:</strong> {ds.limitations}</p>
                    <p className="text-xs text-emerald-300/90 flex items-center gap-1 pt-1">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> {ds.training_use}
                    </p>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}
