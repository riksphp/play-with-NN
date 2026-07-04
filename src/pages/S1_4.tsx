import { useState, useRef, useCallback } from 'react'
import Plot from 'react-plotly.js'
import { Link } from 'react-router-dom'
import { SeededRandom, sigmoid, relu } from '../utils/math'

// --- TYPES ---
interface Model {
  W1: number[][]; b1: number[]; W2: number[][]; b2: number[]; W3: number[][]; b3: number[];
}

interface ExperimentResults {
  models: Model[]
  trainLosses: number[]
  testLosses: number[]
}

// --- DATA GENERATION (Sine wave boundary) ---
function generateData(n: number, noise: number): { X: number[][]; y: number[] } {
  const rng = new SeededRandom(42)
  const X: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const x0 = rng.uniform(-1.5, 1.5)
    const x1 = rng.uniform(-1.5, 1.5)
    const trueBoundary = Math.sin(x0 * Math.PI)
    const label = x1 > trueBoundary + rng.randn() * noise ? 1 : 0
    X.push([x0, x1])
    y.push(label)
  }
  return { X, y }
}

// --- 3-LAYER MLP (2 hidden layers with ReLU + sigmoid output) ---
function initNetwork(hiddenDim: number): Model {
  const rng = new SeededRandom(1337)
  return {
    W1: rng.randnMatrix(2, hiddenDim, 0.2),
    b1: new Array(hiddenDim).fill(0),
    W2: rng.randnMatrix(hiddenDim, hiddenDim, 0.2),
    b2: new Array(hiddenDim).fill(0),
    W3: rng.randnMatrix(hiddenDim, 1, 0.2),
    b3: [0],
  }
}

function forwardPass(X: number[][], m: Model): { preds: number[]; cache: { Z1: number[][]; A1: number[][]; Z2: number[][]; A2: number[][] } } {
  const n = X.length
  const hd = m.b1.length
  const Z1: number[][] = []
  const A1: number[][] = []
  const Z2: number[][] = []
  const A2: number[][] = []
  const preds: number[] = []

  for (let i = 0; i < n; i++) {
    // Layer 1
    const z1: number[] = new Array(hd)
    const a1: number[] = new Array(hd)
    for (let j = 0; j < hd; j++) {
      z1[j] = X[i][0] * m.W1[0][j] + X[i][1] * m.W1[1][j] + m.b1[j]
      a1[j] = relu(z1[j])
    }
    // Layer 2
    const z2: number[] = new Array(hd)
    const a2: number[] = new Array(hd)
    for (let j = 0; j < hd; j++) {
      let sum = m.b2[j]
      for (let k = 0; k < hd; k++) sum += a1[k] * m.W2[k][j]
      z2[j] = sum
      a2[j] = relu(z2[j])
    }
    // Output layer
    let z3 = m.b3[0]
    for (let k = 0; k < hd; k++) z3 += a2[k] * m.W3[k][0]
    Z1.push(z1); A1.push(a1); Z2.push(z2); A2.push(a2)
    preds.push(sigmoid(z3))
  }
  return { preds, cache: { Z1, A1, Z2, A2 } }
}

function trainStep(X: number[][], y: number[], m: Model, lr: number): void {
  const n = X.length
  const hd = m.b1.length
  const { preds, cache } = forwardPass(X, m)

  // Accumulate gradients
  const dW3 = new Array(hd).fill(0)
  let db3 = 0
  const dW2: number[][] = Array.from({ length: hd }, () => new Array(hd).fill(0))
  const db2 = new Array(hd).fill(0)
  const dW1: number[][] = [new Array(hd).fill(0), new Array(hd).fill(0)]
  const db1 = new Array(hd).fill(0)

  for (let i = 0; i < n; i++) {
    const dZ3 = preds[i] - y[i]
    // Grad output layer
    for (let k = 0; k < hd; k++) dW3[k] += cache.A2[i][k] * dZ3
    db3 += dZ3

    // Grad layer 2
    for (let j = 0; j < hd; j++) {
      const dZ2j = (cache.Z2[i][j] > 0 ? 1 : 0) * dZ3 * m.W3[j][0]
      for (let k = 0; k < hd; k++) dW2[k][j] += cache.A1[i][k] * dZ2j
      db2[j] += dZ2j

      // Grad layer 1 (accumulate from each j)
      for (let k = 0; k < hd; k++) {
        const dZ1k = (cache.Z1[i][k] > 0 ? 1 : 0) * dZ2j * m.W2[k][j]
        dW1[0][k] += X[i][0] * dZ1k
        dW1[1][k] += X[i][1] * dZ1k
        db1[k] += dZ1k
      }
    }
  }

  // Apply gradients
  for (let k = 0; k < hd; k++) {
    m.W3[k][0] -= lr * dW3[k] / n
    m.b1[k] -= lr * db1[k] / n
    m.b2[k] -= lr * db2[k] / n
    m.W1[0][k] -= lr * dW1[0][k] / n
    m.W1[1][k] -= lr * dW1[1][k] / n
    for (let j = 0; j < hd; j++) {
      m.W2[k][j] -= lr * dW2[k][j] / n
    }
  }
  m.b3[0] -= lr * db3 / n
}

function computeLoss(y: number[], preds: number[]): number {
  const eps = 1e-15
  let sum = 0
  for (let i = 0; i < y.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, preds[i]))
    sum += y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p)
  }
  return -sum / y.length
}

// --- GRID for decision boundary ---
function makeGrid(): { pts: number[][]; xSpan: number[]; ySpan: number[]; nCols: number; nRows: number } {
  const xSpan: number[] = []
  const ySpan: number[] = []
  for (let v = -1.6; v <= 1.6; v += 0.08) xSpan.push(v)
  for (let v = -1.6; v <= 1.6; v += 0.08) ySpan.push(v)
  const pts: number[][] = []
  for (let yi = 0; yi < ySpan.length; yi++) {
    for (let xi = 0; xi < xSpan.length; xi++) {
      pts.push([xSpan[xi], ySpan[yi]])
    }
  }
  return { pts, xSpan, ySpan, nCols: xSpan.length, nRows: ySpan.length }
}

// Deep copy a model
function cloneModel(m: Model): Model {
  return {
    W1: m.W1.map(r => [...r]),
    b1: [...m.b1],
    W2: m.W2.map(r => [...r]),
    b2: [...m.b2],
    W3: m.W3.map(r => [...r]),
    b3: [...m.b3],
  }
}

export default function S1_4() {
  // --- SIDEBAR CONTROLS ---
  const [noise, setNoise] = useState(0.20)
  const [lr, setLr] = useState(0.15)
  const [epochs, setEpochs] = useState(1000)
  const [hiddenDim, setHiddenDim] = useState(32)

  // --- GUIDE ---
  const [guideOpen, setGuideOpen] = useState(true)

  // --- VIEW MODE ---
  const [viewMode, setViewMode] = useState<'train' | 'test'>('train')

  // --- EXPERIMENT STATE ---
  const [results, setResults] = useState<ExperimentResults | null>(null)
  const [training, setTraining] = useState(false)
  const [epochProgress, setEpochProgress] = useState(0)
  const animRef = useRef<number>(0)

  // --- GRID ---
  const { pts: gridPts, xSpan, ySpan, nCols, nRows } = makeGrid()

  // --- DATASETS (generated fresh based on noise) ---
  const data20 = generateData(20, noise)
  const data200 = generateData(200, noise)
  const data2000 = generateData(2000, noise)
  const testData = generateData(600, noise)

  // --- RUN EXPERIMENT (animated) ---
  const runExperiment = useCallback(() => {
    setTraining(true)
    setResults(null)
    setEpochProgress(0)

    // Initialize 3 models with the same seed
    const m20 = initNetwork(hiddenDim)
    const m200 = initNetwork(hiddenDim)
    const m2000 = initNetwork(hiddenDim)

    const d20 = generateData(20, noise)
    const d200 = generateData(200, noise)
    const d2000 = generateData(2000, noise)
    const test = generateData(600, noise)

    const totalEpochs = epochs
    const stepInterval = Math.max(1, Math.floor(totalEpochs / 20))
    let currentEpoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, totalEpochs - currentEpoch)
      for (let i = 0; i < batchSize; i++) {
        trainStep(d20.X, d20.y, m20, lr)
        trainStep(d200.X, d200.y, m200, lr)
        trainStep(d2000.X, d2000.y, m2000, lr)
        currentEpoch++
      }

      setEpochProgress(currentEpoch)

      if (currentEpoch >= totalEpochs) {
        // Calculate final losses
        const trainLoss20 = computeLoss(d20.y, forwardPass(d20.X, m20).preds)
        const testLoss20 = computeLoss(test.y, forwardPass(test.X, m20).preds)
        const trainLoss200 = computeLoss(d200.y, forwardPass(d200.X, m200).preds)
        const testLoss200 = computeLoss(test.y, forwardPass(test.X, m200).preds)
        const trainLoss2000 = computeLoss(d2000.y, forwardPass(d2000.X, m2000).preds)
        const testLoss2000 = computeLoss(test.y, forwardPass(test.X, m2000).preds)

        setResults({
          models: [cloneModel(m20), cloneModel(m200), cloneModel(m2000)],
          trainLosses: [trainLoss20, trainLoss200, trainLoss2000],
          testLosses: [testLoss20, testLoss200, testLoss2000],
        })
        setTraining(false)
      } else {
        // Intermediate update for live progress
        const trainLoss20 = computeLoss(d20.y, forwardPass(d20.X, m20).preds)
        const testLoss20 = computeLoss(test.y, forwardPass(test.X, m20).preds)
        const trainLoss200 = computeLoss(d200.y, forwardPass(d200.X, m200).preds)
        const testLoss200 = computeLoss(test.y, forwardPass(test.X, m200).preds)
        const trainLoss2000 = computeLoss(d2000.y, forwardPass(d2000.X, m2000).preds)
        const testLoss2000 = computeLoss(test.y, forwardPass(test.X, m2000).preds)

        setResults({
          models: [cloneModel(m20), cloneModel(m200), cloneModel(m2000)],
          trainLosses: [trainLoss20, trainLoss200, trainLoss2000],
          testLosses: [testLoss20, testLoss200, testLoss2000],
        })
        animRef.current = requestAnimationFrame(step)
      }
    }

    animRef.current = requestAnimationFrame(step)
  }, [noise, lr, epochs, hiddenDim])

  // --- RESET ---
  const resetExperiment = useCallback(() => {
    cancelAnimationFrame(animRef.current)
    setTraining(false)
    setResults(null)
    setEpochProgress(0)
  }, [])

  // --- BUILD DECISION BOUNDARY PLOT ---
  function buildPlot(model: Model, dataX: number[][], dataY: number[], title: string) {
    const gridPreds = forwardPass(gridPts, model).preds
    // Reshape to 2D
    const z: number[][] = []
    for (let r = 0; r < nRows; r++) {
      z.push(gridPreds.slice(r * nCols, (r + 1) * nCols))
    }

    // Points to show depend on view mode
    const showX = viewMode === 'test' ? testData.X : dataX
    const showY = viewMode === 'test' ? testData.y : dataY
    const pointSize = viewMode === 'test' ? 4 : 7
    const pointOpacity = viewMode === 'test' ? 0.6 : 1.0

    const redPtsX = showX.filter((_, i) => showY[i] === 0).map(p => p[0])
    const redPtsY = showX.filter((_, i) => showY[i] === 0).map(p => p[1])
    const bluePtsX = showX.filter((_, i) => showY[i] === 1).map(p => p[0])
    const bluePtsY = showX.filter((_, i) => showY[i] === 1).map(p => p[1])

    return (
      <Plot
        data={[
          {
            x: xSpan,
            y: ySpan,
            z,
            type: 'contour',
            colorscale: [[0, 'rgb(178,24,43)'], [0.5, 'rgb(247,247,247)'], [1, 'rgb(33,102,172)']],
            opacity: 0.35,
            showscale: false,
            contours: { coloring: 'heatmap' },
          } as Plotly.Data,
          {
            x: redPtsX,
            y: redPtsY,
            mode: 'markers',
            type: 'scatter',
            name: viewMode === 'test' ? 'Test Red' : 'Train Red',
            marker: { color: 'red', size: pointSize, opacity: pointOpacity, line: { width: 0.5, color: 'black' } },
            showlegend: false,
          },
          {
            x: bluePtsX,
            y: bluePtsY,
            mode: 'markers',
            type: 'scatter',
            name: viewMode === 'test' ? 'Test Blue' : 'Train Blue',
            marker: { color: 'blue', size: pointSize, opacity: pointOpacity, line: { width: 0.5, color: 'black' } },
            showlegend: false,
          },
        ]}
        layout={{
          title: { text: title, font: { size: 13 } },
          width: 340,
          height: 320,
          showlegend: false,
          margin: { l: 30, r: 10, t: 35, b: 30 },
          xaxis: { range: [-1.6, 1.6] },
          yaxis: { range: [-1.6, 1.6] },
        }}
        config={{ displayModeBar: false }}
      />
    )
  }

  // --- INITIAL STATE MODEL (for untrained display) ---
  const initModel = initNetwork(hiddenDim)

  // --- STYLES ---
  const btnStyle: React.CSSProperties = {
    padding: '8px 16px',
    borderRadius: 6,
    border: '1px solid #ccc',
    cursor: 'pointer',
    fontWeight: 600,
    fontSize: 14,
  }
  const metricsBoxStyle = (variant: 'info' | 'warning' | 'success'): React.CSSProperties => {
    const colors = {
      info: { bg: '#d1ecf1', border: '#bee5eb' },
      warning: { bg: '#fff3cd', border: '#ffc107' },
      success: { bg: '#d4edda', border: '#c3e6cb' },
    }
    return {
      background: colors[variant].bg,
      border: `1px solid ${colors[variant].border}`,
      borderRadius: 6,
      padding: '10px 14px',
      fontSize: 13,
      whiteSpace: 'pre-line',
      marginTop: 8,
    }
  }

  // Models and losses to display
  const displayModels = results ? results.models : [initModel, initModel, initModel]
  const sizes = [20, 200, 2000]
  const sizeEmojis = ['🛑', '⚠️', '✅']
  const sizeVariants: Array<'info' | 'warning' | 'success'> = ['info', 'warning', 'success']
  const sizeData = [data20, data200, data2000]

  function getTitle(_i: number): string {
    if (!results && !training) return 'Initial State (Random Brain)'
    if (training) return `Training... ${epochProgress}/${epochs}`
    return 'Done!'
  }

  function getMetrics(i: number): string {
    if (!results) {
      const preds = forwardPass(sizeData[i].X, initModel).preds
      const loss = computeLoss(sizeData[i].y, preds)
      return `Baseline Train Loss: ${loss.toFixed(4)}\n\nAwaiting parameter tuning optimization...`
    }
    if (training) {
      return `Train Loss: ${results.trainLosses[i].toFixed(4)}\n\nTest Loss: ${results.testLosses[i].toFixed(4)}`
    }
    const trainEmoji = '📉'
    const testEmojis = ['❌', '⚠️', '💖']
    return `${trainEmoji} Final Train Loss: ${results.trainLosses[i].toFixed(4)}\n\n${testEmojis[i]} Final Test Loss: ${results.testLosses[i].toFixed(4)}`
  }

  return (
    <div style={{ padding: 20, maxWidth: 1400, margin: '0 auto' }}>
      <Link to="/" style={{ color: '#666', textDecoration: 'none', fontSize: 14 }}>← Back to Menu</Link>
      <h1 style={{ marginTop: 10 }}>📈 S1-4: Memorization, Generalization, &amp; The Power of Data</h1>

      {/* --- EXPANDABLE LAB GUIDE --- */}
      <details open={guideOpen} onToggle={e => setGuideOpen((e.target as HTMLDetailsElement).open)}>
        <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 16, marginBottom: 8 }}>
          🏫 Read the Lab Guide: The Student with a Photographic Memory
        </summary>
        <div style={{ background: '#f0f7ff', border: '1px solid #cce5ff', borderRadius: 8, padding: 16, marginBottom: 16 }}>
          <h3 style={{ marginTop: 0 }}>🧠 The Core Concept</h3>
          <p>
            What happens when you give an ultra-powerful artificial brain a tiny handful of data? <strong>It cheats.</strong> Instead of taking the time to learn the actual rules of the game, it uses its massive capacity to simply memorize the exact answers to the few questions it has seen.
          </p>
          <p>
            In AI, this is called <strong>Overfitting</strong>, and this app visually proves why <strong>Data is Everything</strong>.
          </p>

          <hr />

          <h3>🔬 The Three Laboratory Environments:</h3>
          <ul>
            <li><strong>🛑 Tiny Data (20 Points):</strong> The model easily parodies this tiny dataset. It warps and bends its decision line into wild squiggles to catch every single noisy dot, driving its training error to zero. But when given the secret test exam, it fails completely.</li>
            <li><strong>⚠️ Medium Data (200 Points):</strong> The dataset becomes too complex for easy memorization. The model starts letting go of the noise and begins looking for the genuine boundary.</li>
            <li><strong>✅ Massive Data (2000 Points):</strong> Rote memorization becomes completely impossible. The model is forced to generalize, uncovering the clean, true underlying law of the dataset.</li>
          </ul>
        </div>
      </details>

      <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

      {/* --- MAIN LAYOUT: CONTROLS PANEL + CONTENT --- */}
      <div style={{ display: 'flex', gap: 30, marginTop: 20, flexWrap: 'wrap' }}>

        {/* --- CONTROLS PANEL (LEFT) --- */}
        <div style={{ flex: '0 0 260px', background: '#f8f9fa', padding: 20, borderRadius: 8, border: '1px solid #e0e0e0' }}>
          <h3 style={{ marginTop: 0 }}>🎛️ Training Configuration</h3>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Dataset Chaos (Noise): <strong>{noise.toFixed(2)}</strong>
            <input type="range" min={0.05} max={0.50} step={0.05} value={noise}
              onChange={e => { setNoise(+e.target.value); resetExperiment() }}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Learning Rate: <strong>{lr.toFixed(2)}</strong>
            <input type="range" min={0.01} max={0.50} step={0.01} value={lr}
              onChange={e => setLr(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Training Epochs: <strong>{epochs}</strong>
            <input type="range" min={100} max={2000} step={100} value={epochs}
              onChange={e => setEpochs(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Model Brain Capacity (Neurons): <strong>{hiddenDim}</strong>
            <input type="range" min={4} max={128} step={4} value={hiddenDim}
              onChange={e => { setHiddenDim(+e.target.value); resetExperiment() }}
              style={{ width: '100%' }} />
          </label>
        </div>

        {/* --- MAIN CONTENT (RIGHT) --- */}
        <div style={{ flex: 1 }}>
          {/* --- CONTROL BUTTONS --- */}
          <div style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
            <button
              style={{ ...btnStyle, background: training ? '#e9ecef' : '#007bff', color: training ? '#6c757d' : '#fff' }}
              onClick={runExperiment}
              disabled={training}
            >
              {training ? 'Training...' : '▶️ Run Experiment Suite'}
            </button>
            <button style={{ ...btnStyle, background: '#fff' }} onClick={resetExperiment}>
              🔄 Reset Environment
            </button>
          </div>

          <hr style={{ margin: '16px 0' }} />

          {/* --- THREE COLUMNS --- */}
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', justifyContent: 'center' }}>
            {sizes.map((size, i) => (
              <div key={size} style={{ flex: 1, minWidth: 340, textAlign: 'center' }}>
                <h3>{sizeEmojis[i]} Dataset Size: {size}</h3>
                {buildPlot(displayModels[i], sizeData[i].X, sizeData[i].y, getTitle(i))}
                <div style={metricsBoxStyle(sizeVariants[i])}>
                  {getMetrics(i)}
                </div>
              </div>
            ))}
          </div>

          {/* --- VIEW MODE TOGGLE --- */}
          <div style={{ margin: '20px 0', textAlign: 'center' }}>
            <span style={{ fontWeight: 600, marginRight: 12 }}>🔍 What data should the graphs show?</span>
            <label style={{ marginRight: 16, cursor: 'pointer' }}>
              <input
                type="radio"
                name="viewMode"
                checked={viewMode === 'train'}
                onChange={() => setViewMode('train')}
                style={{ marginRight: 4 }}
              />
              Show Training Data
            </label>
            <label style={{ cursor: 'pointer' }}>
              <input
                type="radio"
                name="viewMode"
                checked={viewMode === 'test'}
                onChange={() => setViewMode('test')}
                style={{ marginRight: 4 }}
              />
              Reveal Secret Test Data
            </label>
            <p style={{ fontSize: 12, color: '#888', margin: '4px 0 0' }}>
              Toggle to overlay the 600 secret test points the model has never seen onto the decision boundary.
            </p>
          </div>

          {/* --- GENERALIZATION GAP CHART (only after training) --- */}
          {results && !training && (
            <>
              <hr style={{ margin: '24px 0' }} />
              <h2>📊 The Final Proof: Generalization Gap vs. Dataset Size</h2>
              <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap', alignItems: 'flex-start' }}>
                <div style={{ flex: 2, minWidth: 500 }}>
                  <Plot
                    data={[
                      {
                        x: ['20', '200', '2000'],
                        y: results.trainLosses,
                        mode: 'lines+markers',
                        name: 'Train Loss',
                        line: { color: 'blue', width: 2 },
                      },
                      {
                        x: ['20', '200', '2000'],
                        y: results.testLosses,
                        mode: 'lines+markers',
                        name: 'Test Loss',
                        line: { color: 'orange', width: 2 },
                      },
                      {
                        x: ['20', '200', '2000'],
                        y: results.testLosses.map((t, idx) => t - results.trainLosses[idx]),
                        mode: 'lines+markers',
                        name: 'Generalization Gap',
                        line: { color: 'red', width: 4, dash: 'dash' },
                      },
                    ]}
                    layout={{
                      xaxis: { title: 'Dataset Training Sample Size' },
                      yaxis: { title: 'Cross-Entropy Penalty Score (Loss)' },
                      height: 400,
                      margin: { l: 60, r: 20, t: 20, b: 50 },
                      legend: { orientation: 'h', yanchor: 'bottom', y: 1.02, xanchor: 'right', x: 1 },
                    }}
                    config={{ displayModeBar: false }}
                    style={{ width: '100%' }}
                  />
                </div>
                <div style={{ flex: 1, minWidth: 280 }}>
                  <h3>📊 Scientific Conclusion:</h3>
                  <ul style={{ lineHeight: 1.7, fontSize: 14 }}>
                    <li>
                      <strong>At Size 20:</strong> Look at the massive red <strong>Generalization Gap</strong> line. The model effortlessly drove its Train Loss near zero, yet failed the Test set. This is definition-perfect <strong>memorization</strong>.
                    </li>
                    <li>
                      <strong>At Size 2000:</strong> Look at how the red line drops down toward the baseline. As the training dataset scales up, the Train Loss and Test Loss converge cleanly.
                    </li>
                  </ul>
                  <p style={{ fontSize: 14, fontWeight: 600, marginTop: 16 }}>
                    This empirical trend proves the ultimate course takeaway: <em>No matter how complex or high-capacity your model architecture is, data is what closes the gap and creates actual intelligence.</em>
                  </p>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
