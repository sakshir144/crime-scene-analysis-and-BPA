// Remove stray token at top
import { useMemo, useState } from 'react'
import './App.css'

function App() {
  const [file, setFile] = useState(null)
  const [previewURL, setPreviewURL] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [showModal, setShowModal] = useState(false)
  const [patternFilter, setPatternFilter] = useState('All')
  const [sortKey, setSortKey] = useState('area')
  const [sortDir, setSortDir] = useState('desc')

  const handleFileChange = (e) => {
    const f = e.target.files?.[0] || null
    setFile(f)
    setResult(null)
    setError('')
    if (previewURL) URL.revokeObjectURL(previewURL)
    setPreviewURL(f ? URL.createObjectURL(f) : null)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    const f = e.dataTransfer.files?.[0]
    if (f) {
      setFile(f)
      setResult(null)
      setError('')
      if (previewURL) URL.revokeObjectURL(previewURL)
      setPreviewURL(URL.createObjectURL(f))
    }
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(true)
  }
  const handleDragLeave = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!file) return
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch('http://localhost:8000/analyze', {
        method: 'POST',
        body: formData,
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Request failed')
      setResult(data)
      setPatternFilter('All')
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const downloadReport = () => {
    if (!result) return
    const reportStr = JSON.stringify(result.report, null, 2)
    const blob = new Blob([reportStr], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'blood_pattern_report.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadTextReport = () => {
    if (!result) return
    const text = result.report_text || 'No report text available.'
    const blob = new Blob([text], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'forensic_report.txt'
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadRegionsCSV = () => {
    if (!result) return
    const headers = ['index','pattern','area','angle_degrees','direction','distance','speed_category']
    const rows = result.report.regions.map((r, idx) => [
      idx + 1,
      r.pattern,
      Math.round(r.area),
      Math.round(r.metrics.angle_degrees),
      r.metrics.direction,
      r.metrics.distance,
      r.metrics.speed_category,
    ])
    const csv = [headers.join(','), ...rows.map(r => r.join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'regions.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadObjectsCSV = () => {
    if (!result) return
    const headers = ['index','class','confidence','x1','y1','x2','y2']
    const rows = (result.report.objects || []).map((o, idx) => [
      idx + 1,
      o.class,
      o.confidence.toFixed(3),
      o.bbox[0].toFixed(1),
      o.bbox[1].toFixed(1),
      o.bbox[2].toFixed(1),
      o.bbox[3].toFixed(1),
    ])
    const csv = [headers.join(','), ...rows.map(r => r.join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'objects.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const annotatedSrc = result?.annotated_image_png_base64
    ? `data:image/png;base64,${result.annotated_image_png_base64}`
    : null

  const patterns = result ? Object.keys(result.report.summary.patterns_count) : []
  const objectCounts = result ? result.report.summary.objects_by_class || {} : {}

  const filteredSortedRegions = useMemo(() => {
    if (!result) return []
    let regs = [...result.report.regions]
    if (patternFilter !== 'All') {
      regs = regs.filter(r => r.pattern === patternFilter)
    }
    regs.sort((a, b) => {
      const av = sortKey === 'area' ? a.area : sortKey === 'angle' ? a.metrics.angle_degrees : sortKey === 'distance' ? a.metrics.distance : a.metrics.speed_category
      const bv = sortKey === 'area' ? b.area : sortKey === 'angle' ? b.metrics.angle_degrees : sortKey === 'distance' ? b.metrics.distance : b.metrics.speed_category
      if (typeof av === 'string' && typeof bv === 'string') {
        return sortDir === 'asc' ? av.localeCompare(bv) : bv.localeCompare(av)
      }
      return sortDir === 'asc' ? av - bv : bv - av
    })
    return regs
  }, [result, patternFilter, sortKey, sortDir])

  return (
    <div className="container">
      <header className="header">
        <div className="brand">
          <div className="logo">🩸</div>
          <div>
            <h1 className="title">Blood Pattern Analyzer</h1>
            <p className="subtitle">Upload a crime scene image to detect blood patterns and metrics.</p>
          </div>
        </div>
        <div className="actions">
          {result && (
            <>
              <button onClick={downloadReport}>Download JSON</button>
              <button className="btn-secondary" onClick={downloadRegionsCSV}>Download Regions CSV</button>
              <button className="btn-secondary" onClick={downloadObjectsCSV}>Download Objects CSV</button>
              <button className="btn-secondary" onClick={downloadTextReport}>Download Text Report</button>
            </>
          )}
        </div>
      </header>

      <form onSubmit={handleSubmit} className="card">
        <div
          className={`dropzone ${dragActive ? 'drag' : ''} ${file ? 'has-file' : ''}`}
          onDragEnter={handleDragOver}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => document.getElementById('fileInput').click()}
        >
          {!file && (
            <div className="dropzone-content">
              <div className="drop-icon">⬆️</div>
              <div>
                <p className="drop-title">Drag & drop image here</p>
                <p className="drop-subtitle">or click to browse</p>
              </div>
            </div>
          )}
          {file && (
            <div className="file-preview">
              {previewURL && <img src={previewURL} alt="Preview" className="file-thumb" />}
              <div className="file-meta">
                <p className="file-name">{file.name}</p>
                <p className="file-size">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
              </div>
              <button type="button" className="btn-danger" onClick={() => { setFile(null); setPreviewURL(null) }}>Remove</button>
            </div>
          )}
        </div>

        <input id="fileInput" type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
        <div className="form-actions">
          <button type="submit" disabled={!file || loading}>
            {loading ? 'Analyzing…' : 'Analyze Image'}
          </button>
          {loading && (
            <div className="progress">
              <div className="progress-bar" />
            </div>
          )}
        </div>
      </form>

      {error && <div className="error">{error}</div>}

      {result && (
        <div className="results">
          <div className="card">
            <h2>Summary</h2>
            <div className="summary-grid">
              <div className="summary-card">
                <div className="summary-label">Total Regions</div>
                <div className="summary-value">{result.report.summary.total_regions}</div>
              </div>
              <div className="summary-card">
                <div className="summary-label">Total Objects</div>
                <div className="summary-value">{result.report.summary.total_objects}</div>
              </div>
              {Object.entries(result.report.summary.patterns_count).map(([k, v]) => (
                <div key={k} className="summary-card">
                  <div className="summary-label">{k}</div>
                  <div className="summary-value">{v}</div>
                </div>
              ))}
              {Object.entries(objectCounts).map(([k, v]) => (
                <div key={k} className="summary-card">
                  <div className="summary-label">{k}</div>
                  <div className="summary-value">{v}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="image-header">
              <h2>Annotated Image</h2>
              {annotatedSrc && (
                <button className="btn-secondary" onClick={() => setShowModal(true)}>View Fullscreen</button>
              )}
            </div>
            {annotatedSrc ? (
              <img src={annotatedSrc} alt="Annotated" className="annotated" />
            ) : (
              <p>No annotated image available.</p>
            )}
          </div>

          <div className="card">
            <div className="regions-header">
              <h2>Regions</h2>
              <div className="toolbar">
                <label>
                  Pattern
                  <select value={patternFilter} onChange={(e) => setPatternFilter(e.target.value)}>
                    <option>All</option>
                    {patterns.map(p => <option key={p}>{p}</option>)}
                  </select>
                </label>
                <label>
                  Sort by
                  <select value={sortKey} onChange={(e) => setSortKey(e.target.value)}>
                    <option value="area">Area</option>
                    <option value="angle">Angle</option>
                    <option value="distance">Distance</option>
                    <option value="speed">Speed</option>
                  </select>
                </label>
                <label>
                  Direction
                  <select value={sortDir} onChange={(e) => setSortDir(e.target.value)}>
                    <option value="desc">Desc</option>
                    <option value="asc">Asc</option>
                  </select>
                </label>
              </div>
            </div>

            {filteredSortedRegions.length === 0 ? (
              <p>No regions detected.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>#</th><th>Pattern</th><th>Area</th><th>Angle</th><th>Direction</th><th>Distance</th><th>Speed</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSortedRegions.map((r, idx) => (
                    <tr key={idx}>
                      <td>{idx + 1}</td>
                      <td><span className="chip">{r.pattern}</span></td>
                      <td>{Math.round(r.area)}</td>
                      <td>{Math.round(r.metrics.angle_degrees)}</td>
                      <td>{r.metrics.direction}</td>
                      <td>{r.metrics.distance}</td>
                      <td>{r.metrics.speed_category}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          <div className="card">
            <h2>Objects</h2>
            {(result.report.objects || []).length === 0 ? (
              <p>No objects detected.</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>#</th><th>Class</th><th>Confidence</th><th>x1</th><th>y1</th><th>x2</th><th>y2</th>
                  </tr>
                </thead>
                <tbody>
                  {result.report.objects.map((o, idx) => (
                    <tr key={idx}>
                      <td>{idx + 1}</td>
                      <td><span className="chip">{o.class}</span></td>
                      <td>{o.confidence.toFixed(2)}</td>
                      <td>{o.bbox[0].toFixed(0)}</td>
                      <td>{o.bbox[1].toFixed(0)}</td>
                      <td>{o.bbox[2].toFixed(0)}</td>
                      <td>{o.bbox[3].toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {showModal && annotatedSrc && (
        <div className="modal" onClick={() => setShowModal(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <img src={annotatedSrc} alt="Annotated Full" />
            <button className="btn-secondary" onClick={() => setShowModal(false)}>Close</button>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
