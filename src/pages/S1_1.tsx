import { useState, useRef, useCallback } from 'react'
import Plot from 'react-plotly.js'
import { Link } from 'react-router-dom'
import { SeededRandom, sigmoid, relu } from '../utils/math'

// --- DATA GENERATION ---
function generateRingData(noise: number): { X: number[][]; y: number[] } {
  const rng = new SeededRandom(42)
  const n = 150
  const X: number[][] = []
  const y: number[] = []
  // Inner ring (class 0, red)
  for (let i = 0; i < n; i++) {
    const t = rng.uniform(0, 2 * Math.PI)
    const r = 1.0 + rng.randn() * noise
    X.push([r * Math.cos(t), r * Math.sin(t)])
    y.push(0)
  }
  // Outer ring (class 1, blue)
  for (let i = 0; i < n; i++) {
    const t = rng.uniform(0, 2 * Math.PI)
    const r = 2.5 + rng.randn() * noise
    X.push([r * Math.cos(t), r * Math.sin(t)])
    y.push(1)
  }
  return { X, y }
}

function makeGrid(xMin: number, xMax: number, yMin: number, yMax: number, step: number) {
  const xVals: number[] = []
  const yVals: number[] = []
  const pts: number[][] = []
  for (let xv = xMin; xv <= xMax; xv += step) xVals.push(xv)
  for (let yv = yMin; yv <= yMax; yv += step) yVals.push(yv)
  for (let yi = 0; yi < yVals.length; yi++) {
    for (let xi = 0; xi < xVals.length; xi++) {
      pts.push([xVals[xi], yVals[yi]])
    }
  }
  return { pts, xVals, yVals, nCols: xVals.length, nRows: yVals.length }
}

function computeLoss(yTrue: number[], yPred: number[]): number {
  const eps = 1e-15
  let sum = 0
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, yPred[i]))
    sum += yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p)
  }
  return -sum / yTrue.length
}

// --- TYPES ---
interface ModelAState {
  W: [number, number]
  b: number
  trained: boolean
  loss: number
  epoch: number
  totalEpochs: number
  gridPreds: number[] | null
}

interface ModelBState {
  W1: number[][]
  b1: number[]
  W2: number[]
  b2: number
  trained: boolean
  loss: number
  epoch: number
  totalEpochs: number
  gridPreds: number[] | null
  avgW1: number
  avgB1: number
}

export default function S1_1() {
  // --- SIDEBAR CONTROLS ---
  const [noise, setNoise] = useState(0.15)
  const [lrA, setLrA] = useState(0.10)
  const [epochsA, setEpochsA] = useState(1000)
  const [hiddenDim, setHiddenDim] = useState(12)
  const [lrB, setLrB] = useState(0.20)
  const [epochsB, setEpochsB] = useState(3000)

  // --- EXPANDABLE GUIDE ---
  const [guideOpen, setGuideOpen] = useState(true)

  // --- MODEL STATES ---
  const [modelA, setModelA] = useState<ModelAState>(() => initModelA())
  const [modelB, setModelB] = useState<ModelBState>(() => initModelB(hiddenDim))
  const [trainingA, setTrainingA] = useState(false)
  const [trainingB, setTrainingB] = useState(false)
  const animFrameA = useRef<number>(0)
  const animFrameB = useRef<number>(0)

  // --- INIT FUNCTIONS ---
  function initModelA(): ModelAState {
    const rng = new SeededRandom(10)
    return {
      W: [rng.randn() * 0.01, rng.randn() * 0.01],
      b: 0,
      trained: false,
      loss: 0,
      epoch: 0,
      totalEpochs: 0,
      gridPreds: null,
    }
  }

  function initModelB(hd: number): ModelBState {
    const rng = new SeededRandom(42)
    const W1: number[][] = [
      Array.from({ length: hd }, () => rng.randn() * 0.1),
      Array.from({ length: hd }, () => rng.randn() * 0.1),
    ]
    const b1 = new Array(hd).fill(0)
    const W2 = Array.from({ length: hd }, () => rng.randn() * 0.1)
    return {
      W1,
      b1,
      W2,
      b2: 0,
      trained: false,
      loss: 0,
      epoch: 0,
      totalEpochs: 0,
      gridPreds: null,
      avgW1: 0,
      avgB1: 0,
    }
  }

  // --- DATA & GRID ---
  const { X, y } = generateRingData(noise)
  const xMin = -4, xMax = 4, yMin2 = -4, yMax2 = 4
  const gridStep = 0.1
  const { pts: gridPts, xVals: gridX, yVals: gridY, nCols, nRows } = makeGrid(xMin, xMax, yMin2, yMax2, gridStep)

  // --- PREDICTION HELPERS ---
  function predictGridA(W: [number, number], b: number): number[] {
    return gridPts.map(pt => sigmoid(pt[0] * W[0] + pt[1] * W[1] + b))
  }

  function predictGridB(W1: number[][], b1: number[], W2: number[], b2: number): number[] {
    return gridPts.map(pt => {
      const z1 = b1.map((bv, j) => pt[0] * W1[0][j] + pt[1] * W1[1][j] + bv)
      const a1 = z1.map(v => relu(v))
      const z2 = a1.reduce((s, v, j) => s + v * W2[j], 0) + b2
      return sigmoid(z2)
    })
  }

  // --- TRAIN MODEL A (BATCH GRADIENT DESCENT, ANIMATED) ---
  const trainModelA = useCallback(() => {
    setTrainingA(true)
    const rng = new SeededRandom(10)
    let W: [number, number] = [rng.randn() * 0.01, rng.randn() * 0.01]
    let b = 0
    const m = X.length
    const stepInterval = Math.max(1, Math.floor(epochsA / 10))
    let epoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, epochsA - epoch)
      for (let i = 0; i < batchSize; i++) {
        let dW0 = 0, dW1 = 0, db = 0
        for (let j = 0; j < m; j++) {
          const z = X[j][0] * W[0] + X[j][1] * W[1] + b
          const p = sigmoid(z)
          const err = p - y[j]
          dW0 += err * X[j][0]
          dW1 += err * X[j][1]
          db += err
        }
        W[0] -= lrA * dW0 / m
        W[1] -= lrA * dW1 / m
        b -= lrA * db / m
        epoch++
      }

      // Compute loss on data
      const preds = X.map(pt => sigmoid(pt[0] * W[0] + pt[1] * W[1] + b))
      const loss = computeLoss(y, preds)
      const gp = predictGridA(W, b)

      if (epoch >= epochsA) {
        setModelA({
          W: [...W],
          b,
          trained: true,
          loss,
          epoch: epochsA,
          totalEpochs: epochsA,
          gridPreds: gp,
        })
        setTrainingA(false)
      } else {
        setModelA({
          W: [...W],
          b,
          trained: false,
          loss,
          epoch,
          totalEpochs: epochsA,
          gridPreds: gp,
        })
        animFrameA.current = requestAnimationFrame(step)
      }
    }

    animFrameA.current = requestAnimationFrame(step)
  }, [X, y, lrA, epochsA, gridPts])

  // --- TRAIN MODEL B (BATCH GRADIENT DESCENT, ANIMATED) ---
  const trainModelB = useCallback(() => {
    setTrainingB(true)
    const hd = hiddenDim
    const rng = new SeededRandom(42)
    const W1: number[][] = [
      Array.from({ length: hd }, () => rng.randn() * 0.1),
      Array.from({ length: hd }, () => rng.randn() * 0.1),
    ]
    const b1 = new Array(hd).fill(0)
    const W2 = Array.from({ length: hd }, () => rng.randn() * 0.1)
    let b2 = 0
    const m = X.length
    const stepInterval = Math.max(1, Math.floor(epochsB / 15))
    let epoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, epochsB - epoch)
      for (let i = 0; i < batchSize; i++) {
        // Forward pass all samples (batch)
        const dW1_acc = [new Array(hd).fill(0), new Array(hd).fill(0)]
        const db1_acc = new Array(hd).fill(0)
        const dW2_acc = new Array(hd).fill(0)
        let db2_acc = 0

        for (let s = 0; s < m; s++) {
          const z1 = b1.map((bv, j) => X[s][0] * W1[0][j] + X[s][1] * W1[1][j] + bv)
          const a1 = z1.map(v => relu(v))
          const z2 = a1.reduce((sum, v, j) => sum + v * W2[j], 0) + b2
          const a2 = sigmoid(z2)
          const dz2 = a2 - y[s]

          for (let j = 0; j < hd; j++) {
            dW2_acc[j] += a1[j] * dz2
          }
          db2_acc += dz2

          for (let j = 0; j < hd; j++) {
            const dz1 = dz2 * W2[j] * (z1[j] > 0 ? 1 : 0)
            dW1_acc[0][j] += X[s][0] * dz1
            dW1_acc[1][j] += X[s][1] * dz1
            db1_acc[j] += dz1
          }
        }

        // Apply gradients
        for (let j = 0; j < hd; j++) {
          W2[j] -= lrB * dW2_acc[j] / m
          W1[0][j] -= lrB * dW1_acc[0][j] / m
          W1[1][j] -= lrB * dW1_acc[1][j] / m
          b1[j] -= lrB * db1_acc[j] / m
        }
        b2 -= lrB * db2_acc / m
        epoch++
      }

      // Compute loss
      const preds = X.map(pt => {
        const z1 = b1.map((bv, j) => pt[0] * W1[0][j] + pt[1] * W1[1][j] + bv)
        const a1 = z1.map(v => relu(v))
        return sigmoid(a1.reduce((s, v, j) => s + v * W2[j], 0) + b2)
      })
      const loss = computeLoss(y, preds)
      const gp = predictGridB(W1, b1, W2, b2)
      const avgW1 = W1.flat().reduce((s, v) => s + Math.abs(v), 0) / (2 * hd)
      const avgB1 = b1.reduce((s, v) => s + v, 0) / hd

      if (epoch >= epochsB) {
        setModelB({
          W1: W1.map(r => [...r]),
          b1: [...b1],
          W2: [...W2],
          b2,
          trained: true,
          loss,
          epoch: epochsB,
          totalEpochs: epochsB,
          gridPreds: gp,
          avgW1,
          avgB1,
        })
        setTrainingB(false)
      } else {
        setModelB({
          W1: W1.map(r => [...r]),
          b1: [...b1],
          W2: [...W2],
          b2,
          trained: false,
          loss,
          epoch,
          totalEpochs: epochsB,
          gridPreds: gp,
          avgW1,
          avgB1,
        })
        animFrameB.current = requestAnimationFrame(step)
      }
    }

    animFrameB.current = requestAnimationFrame(step)
  }, [X, y, lrB, epochsB, hiddenDim, gridPts])

  // --- RESET FUNCTIONS ---
  function resetA() {
    cancelAnimationFrame(animFrameA.current)
    setTrainingA(false)
    setModelA(initModelA())
  }
  function resetB() {
    cancelAnimationFrame(animFrameB.current)
    setTrainingB(false)
    setModelB(initModelB(hiddenDim))
  }

  // --- INITIAL GRID PREDS (for untrained state) ---
  const initialGridPredsA = modelA.gridPreds ?? predictGridA(modelA.W, modelA.b)
  const initialGridPredsB = modelB.gridPreds ?? predictGridB(modelB.W1, modelB.b1, modelB.W2, modelB.b2)

  // Compute initial loss for untrained
  const initialLossA = modelA.epoch === 0 && !modelA.trained
    ? computeLoss(y, X.map(pt => sigmoid(pt[0] * modelA.W[0] + pt[1] * modelA.W[1] + modelA.b)))
    : modelA.loss
  const initialLossB = modelB.epoch === 0 && !modelB.trained
    ? computeLoss(y, X.map(pt => {
        const z1 = modelB.b1.map((bv, j) => pt[0] * modelB.W1[0][j] + pt[1] * modelB.W1[1][j] + bv)
        const a1 = z1.map(v => relu(v))
        return sigmoid(a1.reduce((s, v, j) => s + v * modelB.W2[j], 0) + modelB.b2)
      }))
    : modelB.loss

  // --- PLOT BUILDER ---
  function buildPlot(gridPreds: number[], title: string) {
    // Reshape grid predictions into 2D z array for contour
    const z: number[][] = []
    for (let r = 0; r < nRows; r++) {
      z.push(gridPreds.slice(r * nCols, (r + 1) * nCols))
    }

    const redX = X.filter((_, i) => y[i] === 0).map(p => p[0])
    const redY = X.filter((_, i) => y[i] === 0).map(p => p[1])
    const blueX = X.filter((_, i) => y[i] === 1).map(p => p[0])
    const blueY = X.filter((_, i) => y[i] === 1).map(p => p[1])

    return (
      <Plot
        data={[
          {
            x: gridX,
            y: gridY,
            z,
            type: 'contour',
            colorscale: [[0, 'rgb(178,24,43)'], [0.5, 'rgb(247,247,247)'], [1, 'rgb(33,102,172)']],
            opacity: 0.4,
            showscale: false,
            contours: { coloring: 'heatmap' },
          } as Plotly.Data,
          {
            x: redX,
            y: redY,
            mode: 'markers',
            type: 'scatter',
            marker: { color: 'red', size: 6, line: { width: 1, color: 'black' } },
            showlegend: false,
          },
          {
            x: blueX,
            y: blueY,
            mode: 'markers',
            type: 'scatter',
            marker: { color: 'blue', size: 6, line: { width: 1, color: 'black' } },
            showlegend: false,
          },
        ]}
        layout={{
          title: { text: title, font: { size: 14 } },
          width: 500,
          height: 450,
          showlegend: false,
          margin: { l: 30, r: 20, t: 40, b: 30 },
          xaxis: { range: [xMin, xMax] },
          yaxis: { range: [yMin2, yMax2] },
        }}
        config={{ displayModeBar: false }}
      />
    )
  }

  // --- TITLE FOR PLOTS ---
  function getTitleA(): string {
    if (modelA.trained) return 'Done! The ruler is stuck.'
    if (trainingA) return `Training... Epoch ${modelA.epoch}/${epochsA}`
    return 'Initial State (Random)'
  }
  function getTitleB(): string {
    if (modelB.trained) return 'Done! The circle is captured.'
    if (trainingB) return `Training... Epoch ${modelB.epoch}/${epochsB}`
    return 'Initial State (Random)'
  }

  // --- METRICS ---
  function getMetricsA(): string {
    if (modelA.trained) {
      return `📉 Final Loss: ${modelA.loss.toFixed(4)}\n\nFinal Parameters:\n• Weight 1: ${modelA.W[0].toFixed(3)}\n• Weight 2: ${modelA.W[1].toFixed(3)}\n• Bias: ${modelA.b.toFixed(3)}`
    }
    if (trainingA) {
      return `📉 Live Loss: ${modelA.loss.toFixed(4)}\n\nParameters:\n• Weight 1: ${modelA.W[0].toFixed(3)}\n• Weight 2: ${modelA.W[1].toFixed(3)}\n• Bias: ${modelA.b.toFixed(3)}`
    }
    return `📉 Starting Loss: ${initialLossA.toFixed(4)}\n\nStarting Parameters:\n• Weight 1: ${modelA.W[0].toFixed(3)}\n• Weight 2: ${modelA.W[1].toFixed(3)}\n• Bias: ${modelA.b.toFixed(3)}`
  }

  function getMetricsB(): string {
    const avgW = modelB.avgW1 || modelB.W1.flat().reduce((s, v) => s + Math.abs(v), 0) / (2 * hiddenDim)
    const avgB = modelB.avgB1 || modelB.b1.reduce((s, v) => s + v, 0) / hiddenDim
    if (modelB.trained) {
      return `📉 Final Loss: ${modelB.loss.toFixed(4)}\n\nFinal Parameters (Averages):\n• Avg L1 Weight: ${avgW.toFixed(3)}\n• Avg L1 Bias: ${avgB.toFixed(3)}\n• Final Output Bias: ${modelB.b2.toFixed(3)}`
    }
    if (trainingB) {
      return `📉 Live Loss: ${modelB.loss.toFixed(4)}\n\nParameters (Averages of ${hiddenDim} hinges):\n• Avg L1 Weight: ${avgW.toFixed(3)}\n• Avg L1 Bias: ${avgB.toFixed(3)}\n• Final Output Bias: ${modelB.b2.toFixed(3)}`
    }
    const iAvgW = modelB.W1.flat().reduce((s, v) => s + Math.abs(v), 0) / (2 * hiddenDim)
    const iAvgB = modelB.b1.reduce((s, v) => s + v, 0) / hiddenDim
    return `📉 Starting Loss: ${initialLossB.toFixed(4)}\n\nStarting Parameters (Averages):\n• Avg L1 Weight: ${iAvgW.toFixed(3)}\n• Avg L1 Bias: ${iAvgB.toFixed(3)}\n• Final Output Bias: ${modelB.b2.toFixed(3)}`
  }

  // --- STYLES ---
  const sliderLabelStyle: React.CSSProperties = {
    display: 'block',
    marginBottom: 16,
    fontSize: 14,
  }
  const metricsBoxStyle = (color: string): React.CSSProperties => ({
    background: color === 'blue' ? '#d1ecf1' : '#e2e3e5',
    border: `1px solid ${color === 'blue' ? '#bee5eb' : '#d6d8db'}`,
    borderRadius: 6,
    padding: '12px 16px',
    fontSize: 13,
    whiteSpace: 'pre-line',
    marginTop: 8,
  })
  const btnStyle: React.CSSProperties = {
    padding: '8px 16px',
    borderRadius: 6,
    border: '1px solid #ccc',
    cursor: 'pointer',
    fontWeight: 600,
    fontSize: 14,
  }

  return (
    <div style={{ padding: 20, maxWidth: 1400, margin: '0 auto' }}>
      <Link to="/" style={{ color: '#666', textDecoration: 'none', fontSize: 14 }}>← Back to Menu</Link>
      <h1 style={{ marginTop: 10 }}>🎛️ The Neural Network Playground</h1>

      {/* --- EXPANDABLE GUIDE --- */}
      <details open={guideOpen} onToggle={e => setGuideOpen((e.target as HTMLDetailsElement).open)}>
        <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 16, marginBottom: 8 }}>
          📖 Welcome! How to use this page (Click to hide)
        </summary>
        <div style={{ background: '#f0f7ff', border: '1px solid #cce5ff', borderRadius: 8, padding: 16, marginBottom: 16 }}>
          <h3 style={{ marginTop: 0 }}>The Goal: Teaching AI to Draw a Fence</h3>
          <p>
            Imagine you are a farmer trying to build a fence between two types of sheep. The red dots are your inner flock,
            and the blue dots are your outer flock. You are going to watch two different AI &quot;brains&quot; try to draw a boundary
            between them from scratch!
          </p>

          <h3>🎛️ How to use the Controls Panel</h3>
          <p>The panel on the left allows you to change the rules of the game <em>before</em> you hit Train:</p>
          <ul>
            <li><strong>🌪️ Data Noise:</strong> This makes the real world messier. If you turn this up, the dots will scramble into each other&apos;s territory, making the AI&apos;s job much harder.</li>
            <li><strong>🏃 Learning Rate:</strong> This is how fast the AI tries to learn.
              <ul>
                <li><em>Too small (0.01):</em> It learns so slowly you&apos;ll be waiting all day.</li>
                <li><em>Too high (2.0):</em> It panics, overshoots the answer, and vibrates out of control!</li>
              </ul>
            </li>
            <li><strong>🧱 Hidden Neurons (Model B only):</strong> This gives the AI &quot;hinges&quot; to fold its fence. More neurons = a more perfectly rounded circle.</li>
          </ul>

          <h3>🚀 Getting Started</h3>
          <ol>
            <li>Look at <strong>Model A (The Rigid Ruler)</strong>. It can only draw a straight line. Click <strong>▶️ Train Model A</strong> and watch it fail to capture the circle.</li>
            <li>Look at <strong>Model B (The Origami Folder)</strong>. It has a special ReLU layer that acts as a hinge. Click <strong>▶️ Train Model B</strong> and watch it perfectly fold the background around the red dots!</li>
            <li>Tweak the sliders, hit <strong>🔄 Reset</strong>, and see how your changes affect the AI&apos;s brain!</li>
          </ol>
        </div>
      </details>

      <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

      {/* --- MAIN LAYOUT: CONTROLS + MODELS --- */}
      <div style={{ display: 'flex', gap: 30, flexWrap: 'wrap' }}>

        {/* --- CONTROLS PANEL (LEFT) --- */}
        <div style={{ flex: '0 0 260px', background: '#f8f9fa', padding: 20, borderRadius: 8, border: '1px solid #e0e0e0' }}>
          <h3 style={{ marginTop: 0 }}>⚙️ Global Settings</h3>
          <label style={sliderLabelStyle}>
            🌪️ Data Noise (Chaos Level): <strong>{noise.toFixed(2)}</strong>
            <input type="range" min={0} max={0.5} step={0.05} value={noise}
              onChange={e => { setNoise(+e.target.value); resetA(); resetB() }}
              style={{ width: '100%' }} />
          </label>

          <hr style={{ margin: '16px 0' }} />
          <h3>📐 Model A Settings (Linear)</h3>
          <label style={sliderLabelStyle}>
            🏃 Learning Rate (Model A): <strong>{lrA.toFixed(2)}</strong>
            <input type="range" min={0.01} max={2.0} step={0.05} value={lrA}
              onChange={e => setLrA(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={sliderLabelStyle}>
            ⏳ Training Epochs (Model A): <strong>{epochsA}</strong>
            <input type="range" min={200} max={2000} step={100} value={epochsA}
              onChange={e => setEpochsA(+e.target.value)}
              style={{ width: '100%' }} />
          </label>

          <hr style={{ margin: '16px 0' }} />
          <h3>🧠 Model B Settings (ReLU)</h3>
          <label style={sliderLabelStyle}>
            🧱 Hidden Neurons (Hinges): <strong>{hiddenDim}</strong>
            <input type="range" min={3} max={32} step={1} value={hiddenDim}
              onChange={e => { setHiddenDim(+e.target.value); resetB() }}
              style={{ width: '100%' }} />
          </label>
          <label style={sliderLabelStyle}>
            🏃 Learning Rate (Model B): <strong>{lrB.toFixed(2)}</strong>
            <input type="range" min={0.01} max={2.0} step={0.05} value={lrB}
              onChange={e => setLrB(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={sliderLabelStyle}>
            ⏳ Training Epochs (Model B): <strong>{epochsB}</strong>
            <input type="range" min={500} max={5000} step={500} value={epochsB}
              onChange={e => setEpochsB(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
        </div>

        {/* --- MODEL COLUMNS (RIGHT) --- */}
        <div style={{ flex: 1, minWidth: 600 }}>
          <div style={{ display: 'flex', gap: 30, flexWrap: 'wrap' }}>
            {/* MODEL A */}
            <div style={{ flex: 1, minWidth: 480 }}>
              <h2 style={{ margin: '0 0 4px' }}>Model A: The Rigid Ruler</h2>
              <p style={{ margin: '0 0 10px', fontSize: 14, color: '#555' }}>
                <strong>Architecture:</strong> 0 Hidden Layers | 1 Output Neuron
              </p>
              <div style={{ display: 'flex', gap: 10, marginBottom: 10 }}>
                <button style={{ ...btnStyle, background: trainingA || modelA.trained ? '#e9ecef' : '#007bff', color: trainingA || modelA.trained ? '#6c757d' : '#fff' }}
                  onClick={trainModelA}
                  disabled={trainingA || modelA.trained}>
                  {trainingA ? 'Training...' : '▶️ Train Model A'}
                </button>
                <button style={{ ...btnStyle, background: '#fff' }} onClick={resetA}>
                  🔄 Reset Model A
                </button>
              </div>
              {buildPlot(initialGridPredsA, getTitleA())}
              <div style={metricsBoxStyle('gray')}>
                {getMetricsA()}
              </div>
            </div>

            {/* MODEL B */}
            <div style={{ flex: 1, minWidth: 480 }}>
              <h2 style={{ margin: '0 0 4px' }}>Model B: The Origami Folder</h2>
              <p style={{ margin: '0 0 10px', fontSize: 14, color: '#555' }}>
                <strong>Architecture:</strong> 1 Hidden Layer ({hiddenDim} Neurons) | 1 Output Neuron
              </p>
              <div style={{ display: 'flex', gap: 10, marginBottom: 10 }}>
                <button style={{ ...btnStyle, background: trainingB || modelB.trained ? '#e9ecef' : '#28a745', color: trainingB || modelB.trained ? '#6c757d' : '#fff' }}
                  onClick={trainModelB}
                  disabled={trainingB || modelB.trained}>
                  {trainingB ? 'Training...' : '▶️ Train Model B'}
                </button>
                <button style={{ ...btnStyle, background: '#fff' }} onClick={resetB}>
                  🔄 Reset Model B
                </button>
              </div>
              {buildPlot(initialGridPredsB, getTitleB())}
              <div style={metricsBoxStyle('blue')}>
                {getMetricsB()}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
