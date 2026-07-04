import { useState, useRef, useCallback } from 'react'
import Plot from 'react-plotly.js'
import { Link } from 'react-router-dom'
import { SeededRandom, sigmoid, relu } from '../utils/math'

// --- DATA GENERATION (ring data: inner r=1.0, outer r=2.5) ---
function generateRingData(noise: number): { X: number[][]; y: number[] } {
  const rng = new SeededRandom(42)
  const n = 150
  const X: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const t = rng.uniform(0, 2 * Math.PI)
    const r = 1.0 + rng.randn() * noise
    X.push([r * Math.cos(t), r * Math.sin(t)])
    y.push(0)
  }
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

// --- Matrix multiplication helper ---
function matMul(A: number[][], B: number[][]): number[][] {
  const rows = A.length
  const cols = B[0].length
  const inner = B.length
  const result: number[][] = Array.from({ length: rows }, () => new Array(cols).fill(0))
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      for (let k = 0; k < inner; k++) {
        result[i][j] += A[i][k] * B[k][j]
      }
    }
  }
  return result
}

// --- MODEL STATES ---
interface Model1State {
  W: number[][]  // shape [2][1]
  b: number[][]  // shape [1][1]
  trained: boolean
  loss: number
  epoch: number
  gridPreds: number[] | null
}

interface Model2State {
  W: number[][][]  // array of weight matrices
  b: number[][][]  // array of bias vectors
  trained: boolean
  loss: number
  epoch: number
  gridPreds: number[] | null
}

interface Model3State {
  W: number[][][]
  b: number[][][]
  trained: boolean
  loss: number
  epoch: number
  gridPreds: number[] | null
}

export default function S1_2() {
  // --- SIDEBAR CONTROLS ---
  const [noise, setNoise] = useState(0.15)
  const [lr1, setLr1] = useState(0.1)
  const [ep1, setEp1] = useState(1000)
  const [dep2, setDep2] = useState(5)
  const [wid2, setWid2] = useState(12)
  const [lr2, setLr2] = useState(0.1)
  const [ep2, setEp2] = useState(1500)
  const [dep3, setDep3] = useState(5)
  const [wid3, setWid3] = useState(12)
  const [lr3, setLr3] = useState(0.2)
  const [ep3, setEp3] = useState(1500)

  // --- MODEL STATES ---
  const [model1, setModel1] = useState<Model1State>(() => initModels().m1)
  const [model2, setModel2] = useState<Model2State>(() => initModels().m2)
  const [model3, setModel3] = useState<Model3State>(() => initModels().m3)
  const [training1, setTraining1] = useState(false)
  const [training2, setTraining2] = useState(false)
  const [training3, setTraining3] = useState(false)
  const animFrame1 = useRef<number>(0)
  const animFrame2 = useRef<number>(0)
  const animFrame3 = useRef<number>(0)

  function initModels() {
    // Model 2 init
    const rng2 = new SeededRandom(42)
    const sizes2 = [2, ...Array(dep2 - 1).fill(wid2), 1]
    const W2: number[][][] = []
    const b2: number[][][] = []
    for (let l = 0; l < dep2; l++) {
      W2.push(rng2.randnMatrix(sizes2[l], sizes2[l + 1], 0.1))
      b2.push([new Array(sizes2[l + 1]).fill(0)])
    }

    // Collapse Model 2's starting weights to initialize Model 1
    let W_col = W2[0].map(r => [...r])
    let b_col = [b2[0][0].map(v => v)]
    for (let i = 1; i < dep2; i++) {
      W_col = matMul(W_col, W2[i])
      b_col = [matMul(b_col, W2[i])[0].map((v, j) => v + b2[i][0][j])]
    }

    const m1: Model1State = {
      W: W_col, // shape [2][1]
      b: b_col, // shape [1][1]
      trained: false,
      loss: 0,
      epoch: 0,
      gridPreds: null,
    }

    const m2: Model2State = {
      W: W2,
      b: b2,
      trained: false,
      loss: 0,
      epoch: 0,
      gridPreds: null,
    }

    // Model 3 init
    const rng3 = new SeededRandom(42)
    const sizes3 = [2, ...Array(dep3 - 1).fill(wid3), 1]
    const W3: number[][][] = []
    const b3: number[][][] = []
    for (let l = 0; l < dep3; l++) {
      W3.push(rng3.randnMatrix(sizes3[l], sizes3[l + 1], 0.1))
      b3.push([new Array(sizes3[l + 1]).fill(0)])
    }

    const m3: Model3State = {
      W: W3,
      b: b3,
      trained: false,
      loss: 0,
      epoch: 0,
      gridPreds: null,
    }

    return { m1, m2, m3 }
  }

  function resetAll() {
    cancelAnimationFrame(animFrame1.current)
    cancelAnimationFrame(animFrame2.current)
    cancelAnimationFrame(animFrame3.current)
    setTraining1(false)
    setTraining2(false)
    setTraining3(false)
    const { m1, m2, m3 } = initModels()
    setModel1(m1)
    setModel2(m2)
    setModel3(m3)
  }

  function resetModel1() {
    cancelAnimationFrame(animFrame1.current)
    setTraining1(false)
    const { m1 } = initModels()
    setModel1(m1)
  }

  function resetModel2() {
    cancelAnimationFrame(animFrame2.current)
    setTraining2(false)
    const { m2 } = initModels()
    setModel2(m2)
  }

  function resetModel3() {
    cancelAnimationFrame(animFrame3.current)
    setTraining3(false)
    const { m3 } = initModels()
    setModel3(m3)
  }

  // --- DATA & GRID ---
  const { X, y } = generateRingData(noise)
  const xMin = -4, xMax = 4, yMin2 = -4, yMax2 = 4
  const gridStep = 0.15
  const { pts: gridPts, xVals: gridX, yVals: gridY, nCols, nRows } = makeGrid(xMin, xMax, yMin2, yMax2, gridStep)

  // --- PREDICTION HELPERS ---
  function predictGridModel1(W: number[][], b: number[][]): number[] {
    return gridPts.map(pt => {
      let z = b[0][0]
      for (let k = 0; k < 2; k++) z += pt[k] * W[k][0]
      return sigmoid(z)
    })
  }

  function predictGridModel2(W: number[][][], b: number[][][], numLayers: number): number[] {
    return gridPts.map(pt => {
      let a = pt
      for (let l = 0; l < numLayers; l++) {
        const next: number[] = []
        for (let j = 0; j < W[l][0].length; j++) {
          let sum = b[l][0][j]
          for (let k = 0; k < a.length; k++) sum += a[k] * W[l][k][j]
          next.push(sum)
        }
        a = next // NO activation
      }
      return sigmoid(a[0])
    })
  }

  function predictGridModel3(W: number[][][], b: number[][][], numLayers: number): number[] {
    return gridPts.map(pt => {
      let a = pt
      for (let l = 0; l < numLayers; l++) {
        const next: number[] = []
        for (let j = 0; j < W[l][0].length; j++) {
          let sum = b[l][0][j]
          for (let k = 0; k < a.length; k++) sum += a[k] * W[l][k][j]
          next.push(sum)
        }
        if (l < numLayers - 1) {
          a = next.map(v => relu(v))
        } else {
          return sigmoid(next[0])
        }
      }
      return 0
    })
  }

  // --- TRAIN MODEL 1 (single linear layer, animated) ---
  const trainModel1 = useCallback(() => {
    setTraining1(true)
    // Re-initialize from collapsed weights
    const rng2 = new SeededRandom(42)
    const sizes2 = [2, ...Array(dep2 - 1).fill(wid2), 1]
    const W2Init: number[][][] = []
    const b2Init: number[][][] = []
    for (let l = 0; l < dep2; l++) {
      W2Init.push(rng2.randnMatrix(sizes2[l], sizes2[l + 1], 0.1))
      b2Init.push([new Array(sizes2[l + 1]).fill(0)])
    }
    let W_col = W2Init[0].map(r => [...r])
    let b_col = [b2Init[0][0].map(v => v)]
    for (let i = 1; i < dep2; i++) {
      W_col = matMul(W_col, W2Init[i])
      b_col = [matMul(b_col, W2Init[i])[0].map((v, j) => v + b2Init[i][0][j])]
    }

    const W = W_col.map(r => [...r])
    const b = b_col.map(r => [...r])
    const m = X.length
    const stepInterval = Math.max(1, Math.floor(ep1 / 10))
    let epoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, ep1 - epoch)
      for (let iter = 0; iter < batchSize; iter++) {
        // Forward
        const preds: number[] = []
        for (let i = 0; i < m; i++) {
          const z = X[i][0] * W[0][0] + X[i][1] * W[1][0] + b[0][0]
          preds.push(sigmoid(z))
        }
        // Backward
        let dW0 = 0, dW1 = 0, db = 0
        for (let i = 0; i < m; i++) {
          const dz = preds[i] - y[i]
          dW0 += X[i][0] * dz
          dW1 += X[i][1] * dz
          db += dz
        }
        W[0][0] -= lr1 * dW0 / m
        W[1][0] -= lr1 * dW1 / m
        b[0][0] -= lr1 * db / m
        epoch++
      }

      // Compute loss
      const preds = X.map(pt => sigmoid(pt[0] * W[0][0] + pt[1] * W[1][0] + b[0][0]))
      const loss = computeLoss(y, preds)
      const gp = predictGridModel1(W, b)

      if (epoch >= ep1) {
        setModel1({ W: W.map(r => [...r]), b: b.map(r => [...r]), trained: true, loss, epoch, gridPreds: gp })
        setTraining1(false)
      } else {
        setModel1({ W: W.map(r => [...r]), b: b.map(r => [...r]), trained: false, loss, epoch, gridPreds: gp })
        animFrame1.current = requestAnimationFrame(step)
      }
    }
    animFrame1.current = requestAnimationFrame(step)
  }, [X, y, lr1, ep1, dep2, wid2])

  // --- TRAIN MODEL 2 (deep linear, no activation, animated) ---
  const trainModel2 = useCallback(() => {
    setTraining2(true)
    const rng = new SeededRandom(42)
    const sizes = [2, ...Array(dep2 - 1).fill(wid2), 1]
    const W: number[][][] = []
    const b: number[][][] = []
    for (let l = 0; l < dep2; l++) {
      W.push(rng.randnMatrix(sizes[l], sizes[l + 1], 0.1))
      b.push([new Array(sizes[l + 1]).fill(0)])
    }
    const m = X.length
    const stepInterval = Math.max(1, Math.floor(ep2 / 10))
    let epoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, ep2 - epoch)
      for (let iter = 0; iter < batchSize; iter++) {
        // Forward pass (no activation between layers)
        const activations: number[][] = X.map(x => [...x])
        const allActivations: number[][][] = [activations.map(a => [...a])]
        for (let l = 0; l < dep2; l++) {
          const prev = allActivations[allActivations.length - 1]
          const next = prev.map(x => {
            const out: number[] = []
            for (let j = 0; j < sizes[l + 1]; j++) {
              let sum = b[l][0][j]
              for (let k = 0; k < sizes[l]; k++) sum += x[k] * W[l][k][j]
              out.push(sum)
            }
            return out
          })
          allActivations.push(next)
        }

        // Sigmoid on final output
        const output = allActivations[dep2].map(a => sigmoid(a[0]))

        // Backprop
        let dz: number[][] = output.map((o, i) => [o - y[i]])
        for (let l = dep2 - 1; l >= 0; l--) {
          const prev = allActivations[l]
          const outSize = sizes[l + 1]
          const inSize = sizes[l]
          // Gradients
          for (let j = 0; j < outSize; j++) {
            for (let k = 0; k < inSize; k++) {
              let dw = 0
              for (let i = 0; i < m; i++) dw += prev[i][k] * dz[i][j]
              W[l][k][j] -= lr2 * dw / m
            }
            let db = 0
            for (let i = 0; i < m; i++) db += dz[i][j]
            b[l][0][j] -= lr2 * db / m
          }
          if (l > 0) {
            const newDz: number[][] = []
            for (let i = 0; i < m; i++) {
              const row: number[] = []
              for (let k = 0; k < inSize; k++) {
                let sum = 0
                for (let j = 0; j < outSize; j++) sum += dz[i][j] * W[l][k][j]
                row.push(sum)
              }
              newDz.push(row)
            }
            dz = newDz
          }
        }
        epoch++
      }

      // Compute loss & predictions
      const preds = X.map(pt => {
        let a: number[] = pt
        for (let l = 0; l < dep2; l++) {
          const next: number[] = []
          for (let j = 0; j < sizes[l + 1]; j++) {
            let sum = b[l][0][j]
            for (let k = 0; k < a.length; k++) sum += a[k] * W[l][k][j]
            next.push(sum)
          }
          a = next
        }
        return sigmoid(a[0])
      })
      const loss = computeLoss(y, preds)
      const gp = predictGridModel2(W, b, dep2)

      if (epoch >= ep2) {
        setModel2({ W: W.map(l => l.map(r => [...r])), b: b.map(l => l.map(r => [...r])), trained: true, loss, epoch, gridPreds: gp })
        setTraining2(false)
      } else {
        setModel2({ W: W.map(l => l.map(r => [...r])), b: b.map(l => l.map(r => [...r])), trained: false, loss, epoch, gridPreds: gp })
        animFrame2.current = requestAnimationFrame(step)
      }
    }
    animFrame2.current = requestAnimationFrame(step)
  }, [X, y, lr2, ep2, dep2, wid2])

  // --- TRAIN MODEL 3 (deep + ReLU, animated) ---
  const trainModel3 = useCallback(() => {
    setTraining3(true)
    const rng = new SeededRandom(42)
    const sizes = [2, ...Array(dep3 - 1).fill(wid3), 1]
    const W: number[][][] = []
    const b: number[][][] = []
    for (let l = 0; l < dep3; l++) {
      W.push(rng.randnMatrix(sizes[l], sizes[l + 1], 0.1))
      b.push([new Array(sizes[l + 1]).fill(0)])
    }
    const m = X.length
    const stepInterval = Math.max(1, Math.floor(ep3 / 10))
    let epoch = 0

    function step() {
      const batchSize = Math.min(stepInterval, ep3 - epoch)
      for (let iter = 0; iter < batchSize; iter++) {
        // Forward pass with ReLU between layers, sigmoid at output
        const zValues: number[][][] = []
        const allActivations: number[][][] = [X.map(x => [...x])]
        for (let l = 0; l < dep3; l++) {
          const prev = allActivations[allActivations.length - 1]
          const z = prev.map(x => {
            const out: number[] = []
            for (let j = 0; j < sizes[l + 1]; j++) {
              let sum = b[l][0][j]
              for (let k = 0; k < sizes[l]; k++) sum += x[k] * W[l][k][j]
              out.push(sum)
            }
            return out
          })
          zValues.push(z)
          if (l < dep3 - 1) {
            allActivations.push(z.map(row => row.map(v => relu(v))))
          } else {
            allActivations.push(z.map(row => [sigmoid(row[0])]))
          }
        }

        const output = allActivations[dep3].map(a => a[0])

        // Backprop
        let dz: number[][] = output.map((o, i) => [o - y[i]])
        for (let l = dep3 - 1; l >= 0; l--) {
          const prev = allActivations[l]
          const outSize = sizes[l + 1]
          const inSize = sizes[l]
          for (let j = 0; j < outSize; j++) {
            for (let k = 0; k < inSize; k++) {
              let dw = 0
              for (let i = 0; i < m; i++) dw += prev[i][k] * dz[i][j]
              W[l][k][j] -= lr3 * dw / m
            }
            let dbVal = 0
            for (let i = 0; i < m; i++) dbVal += dz[i][j]
            b[l][0][j] -= lr3 * dbVal / m
          }
          if (l > 0) {
            const newDz: number[][] = []
            for (let i = 0; i < m; i++) {
              const row: number[] = []
              for (let k = 0; k < inSize; k++) {
                let sum = 0
                for (let j = 0; j < outSize; j++) sum += dz[i][j] * W[l][k][j]
                row.push(sum * (zValues[l - 1][i][k] > 0 ? 1 : 0))
              }
              newDz.push(row)
            }
            dz = newDz
          }
        }
        epoch++
      }

      // Compute loss
      const preds = X.map(pt => {
        let a: number[] = pt
        for (let l = 0; l < dep3; l++) {
          const next: number[] = []
          for (let j = 0; j < sizes[l + 1]; j++) {
            let sum = b[l][0][j]
            for (let k = 0; k < a.length; k++) sum += a[k] * W[l][k][j]
            next.push(sum)
          }
          if (l < dep3 - 1) a = next.map(v => relu(v))
          else return sigmoid(next[0])
        }
        return 0
      })
      const loss = computeLoss(y, preds)
      const gp = predictGridModel3(W, b, dep3)

      if (epoch >= ep3) {
        setModel3({ W: W.map(l => l.map(r => [...r])), b: b.map(l => l.map(r => [...r])), trained: true, loss, epoch, gridPreds: gp })
        setTraining3(false)
      } else {
        setModel3({ W: W.map(l => l.map(r => [...r])), b: b.map(l => l.map(r => [...r])), trained: false, loss, epoch, gridPreds: gp })
        animFrame3.current = requestAnimationFrame(step)
      }
    }
    animFrame3.current = requestAnimationFrame(step)
  }, [X, y, lr3, ep3, dep3, wid3])

  // --- PLOT BUILDER ---
  function buildPlot(gridPreds: number[] | null, title: string, defaultPredFn?: () => number[]) {
    const preds = gridPreds ?? (defaultPredFn ? defaultPredFn() : null)
    const z: number[][] = []
    if (preds) {
      for (let r = 0; r < nRows; r++) {
        z.push(preds.slice(r * nCols, (r + 1) * nCols))
      }
    }

    const redX = X.filter((_, i) => y[i] === 0).map(p => p[0])
    const redY = X.filter((_, i) => y[i] === 0).map(p => p[1])
    const blueX = X.filter((_, i) => y[i] === 1).map(p => p[0])
    const blueY = X.filter((_, i) => y[i] === 1).map(p => p[1])

    const traces: Plotly.Data[] = []
    if (preds) {
      traces.push({
        x: gridX,
        y: gridY,
        z,
        type: 'contour',
        colorscale: [[0, 'rgb(178,24,43)'], [0.5, 'rgb(247,247,247)'], [1, 'rgb(33,102,172)']],
        opacity: 0.4,
        showscale: false,
        contours: { coloring: 'heatmap' },
      } as Plotly.Data)
    }
    traces.push({
      x: redX, y: redY, mode: 'markers', type: 'scatter',
      marker: { color: 'red', size: 6, line: { width: 1, color: 'black' } }, showlegend: false,
    })
    traces.push({
      x: blueX, y: blueY, mode: 'markers', type: 'scatter',
      marker: { color: 'blue', size: 6, line: { width: 1, color: 'black' } }, showlegend: false,
    })

    return (
      <Plot
        data={traces}
        layout={{
          title: { text: title, font: { size: 13 } },
          width: 370,
          height: 350,
          showlegend: false,
          margin: { l: 30, r: 10, t: 35, b: 30 },
          xaxis: { range: [xMin, xMax] },
          yaxis: { range: [yMin2, yMax2] },
        }}
        config={{ displayModeBar: false }}
      />
    )
  }

  // --- COLLAPSE VISUALIZATION FOR MODEL 2 ---
  function renderCollapseInfo(): string {
    const W = model2.W
    const b = model2.b
    let currentW = W[0].map(r => [...r])
    let currentB = b[0][0].map(v => v)
    let text = `Starting Dimensions: ${X[0].length} Columns of Data\n`
    for (let i = 1; i < dep2; i++) {
      const nextW = W[i]
      text += `➔ Layer ${i} passes to Layer ${i + 1}: [${currentW.length}×${currentW[0].length}] × [${nextW.length}×${nextW[0].length}]\n`
      const newW = matMul(currentW, nextW)
      const bMat = [currentB]
      const bTimesW = matMul(bMat, nextW)
      currentB = bTimesW[0].map((v, j) => v + b[i][0][j])
      currentW = newW
    }
    text += `\n💥 Total Matrix Collapse Complete!\n`
    text += `All ${dep2} complex layers multiplied out and shrunk right back into just two final weight settings:\n`
    text += `• Weight 1: ${currentW[0][0].toFixed(4)}\n`
    text += `• Weight 2: ${currentW[1][0].toFixed(4)}\n`
    text += `• Bias: ${currentB[0].toFixed(4)}`
    return text
  }

  // --- INITIAL PREDICTIONS ---
  const gridPreds1 = model1.gridPreds ?? predictGridModel1(model1.W, model1.b)
  const gridPreds2 = model2.gridPreds ?? predictGridModel2(model2.W, model2.b, dep2)
  const gridPreds3 = model3.gridPreds ?? predictGridModel3(model3.W, model3.b, dep3)

  // Initial losses
  const loss1 = model1.epoch === 0 && !model1.trained
    ? computeLoss(y, X.map(pt => sigmoid(pt[0] * model1.W[0][0] + pt[1] * model1.W[1][0] + model1.b[0][0])))
    : model1.loss
  const loss2 = model2.epoch === 0 && !model2.trained
    ? computeLoss(y, X.map(pt => {
        let a: number[] = pt
        for (let l = 0; l < dep2; l++) {
          const next: number[] = []
          for (let j = 0; j < model2.W[l][0].length; j++) {
            let sum = model2.b[l][0][j]
            for (let k = 0; k < a.length; k++) sum += a[k] * model2.W[l][k][j]
            next.push(sum)
          }
          a = next
        }
        return sigmoid(a[0])
      }))
    : model2.loss
  const loss3 = model3.epoch === 0 && !model3.trained
    ? computeLoss(y, X.map(pt => {
        let a: number[] = pt
        for (let l = 0; l < dep3; l++) {
          const next: number[] = []
          for (let j = 0; j < model3.W[l][0].length; j++) {
            let sum = model3.b[l][0][j]
            for (let k = 0; k < a.length; k++) sum += a[k] * model3.W[l][k][j]
            next.push(sum)
          }
          if (l < dep3 - 1) a = next.map(v => relu(v))
          else return sigmoid(next[0])
        }
        return 0
      }))
    : model3.loss

  // --- TITLES ---
  function getTitle1(): string {
    if (model1.trained) return 'Done!'
    if (training1) return `Training ${model1.epoch}/${ep1}`
    return 'Ready (Synced Starting Line)'
  }
  function getTitle2(): string {
    if (model2.trained) return 'Done!'
    if (training2) return `Training ${model2.epoch}/${ep2}`
    return 'Ready (Synced Starting Line)'
  }
  function getTitle3(): string {
    if (model3.trained) return 'Done!'
    if (training3) return `Training ${model3.epoch}/${ep3}`
    return 'Ready (Independent Hinge Net)'
  }

  // --- STYLES ---
  const btnStyle: React.CSSProperties = {
    padding: '6px 12px',
    borderRadius: 6,
    border: '1px solid #ccc',
    cursor: 'pointer',
    fontWeight: 600,
    fontSize: 12,
  }
  const metricsStyle = (bgColor: string, borderColor: string): React.CSSProperties => ({
    background: bgColor,
    border: `1px solid ${borderColor}`,
    borderRadius: 6,
    padding: '10px 14px',
    fontSize: 12,
    whiteSpace: 'pre-line' as const,
    marginTop: 8,
  })

  // Suppress "unused" warnings
  void resetAll

  return (
    <div style={{ padding: 20, maxWidth: 1400, margin: '0 auto' }}>
      <Link to="/" style={{ color: '#666', textDecoration: 'none', fontSize: 14 }}>← Back to Menu</Link>
      <h1 style={{ marginTop: 10 }}>🎛️ S1-2: The Deep Learning Illusion Playground</h1>

      {/* --- FULL MARKDOWN EXPLAINER --- */}
      <div style={{ background: '#f0f7ff', border: '1px solid #cce5ff', borderRadius: 8, padding: 16, marginBottom: 16 }}>
        <h3 style={{ marginTop: 0 }}>🧠 What are we trying to achieve here?</h3>
        <p>
          Imagine you are trying to bend a rigid wooden ruler into a perfect circle to fence in the <strong style={{ color: 'red' }}>red dots</strong> and keep the <strong style={{ color: 'blue' }}>blue dots</strong> outside.
        </p>
        <p>
          A standard AI layer acts exactly like that rigid ruler—it can only draw a perfectly straight line. This app is a live science experiment proving a critical rule of Artificial Intelligence: <strong>Adding more layers does absolutely nothing if you don't give them a way to bend.</strong>
        </p>
        <hr />
        <h3>🗂️ Meet the Three Models Competing in the Lab:</h3>
        <ol>
          <li><strong>Model 1 (The Single Ruler):</strong> A basic 1-layer network. It can only draw a straight line.</li>
          <li><strong>Model 2 (The Illusion of Depth):</strong> A {dep2}-layer network, but with <strong>no activation functions</strong>. Beginners think stacking {dep2} layers makes an AI &quot;deep&quot; and smart. Watch how the math forces all {dep2} layers to collapse back into a single straight line!</li>
          <li><strong>Model 3 (The True Deep Net):</strong> A {dep3}-layer network equipped with <strong>ReLU</strong> (the hinge). This activation function acts like a mechanical hinge between layers, allowing the network to fold those straight lines into a complex shape that wraps perfectly around the circle.</li>
        </ol>
      </div>

      <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

      {/* --- MAIN LAYOUT: CONTROLS PANEL + CONTENT --- */}
      <div style={{ display: 'flex', gap: 30, marginTop: 20, flexWrap: 'wrap' }}>

        {/* --- CONTROLS PANEL (LEFT) --- */}
        <div style={{ flex: '0 0 260px', background: '#f8f9fa', padding: 20, borderRadius: 8, border: '1px solid #e0e0e0' }}>
          <h3 style={{ marginTop: 0 }}>🌪️ Environment Setup</h3>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Data Noise (Chaos Level): <strong>{noise.toFixed(2)}</strong>
            <input type="range" min={0} max={0.4} step={0.05} value={noise}
              onChange={e => { setNoise(+e.target.value); resetAll() }}
              style={{ width: '100%' }} />
          </label>

          <hr style={{ margin: '16px 0' }} />
          <h3>📐 Model 1: Simple Line</h3>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Learning Rate (M1): <strong>{lr1.toFixed(2)}</strong>
            <input type="range" min={0.01} max={1.0} step={0.01} value={lr1}
              onChange={e => setLr1(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Training Epochs (M1): <strong>{ep1}</strong>
            <input type="range" min={200} max={2000} step={100} value={ep1}
              onChange={e => setEp1(+e.target.value)}
              style={{ width: '100%' }} />
          </label>

          <hr style={{ margin: '16px 0' }} />
          <h3>🧱 Model 2: Fake Deep Net</h3>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Number of Layers (M2): <strong>{dep2}</strong>
            <input type="range" min={2} max={8} step={1} value={dep2}
              onChange={e => { setDep2(+e.target.value); resetAll() }}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Neurons Per Layer (M2): <strong>{wid2}</strong>
            <input type="range" min={3} max={24} step={1} value={wid2}
              onChange={e => { setWid2(+e.target.value); resetAll() }}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Learning Rate (M2): <strong>{lr2.toFixed(2)}</strong>
            <input type="range" min={0.01} max={1.0} step={0.01} value={lr2}
              onChange={e => setLr2(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Training Epochs (M2): <strong>{ep2}</strong>
            <input type="range" min={200} max={3000} step={100} value={ep2}
              onChange={e => setEp2(+e.target.value)}
              style={{ width: '100%' }} />
          </label>

          <hr style={{ margin: '16px 0' }} />
          <h3>🧠 Model 3: True Deep Net</h3>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Number of Layers (M3): <strong>{dep3}</strong>
            <input type="range" min={2} max={8} step={1} value={dep3}
              onChange={e => { setDep3(+e.target.value); resetAll() }}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Neurons Per Layer (M3): <strong>{wid3}</strong>
            <input type="range" min={3} max={24} step={1} value={wid3}
              onChange={e => { setWid3(+e.target.value); resetAll() }}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Learning Rate (M3): <strong>{lr3.toFixed(2)}</strong>
            <input type="range" min={0.01} max={1.0} step={0.01} value={lr3}
              onChange={e => setLr3(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
          <label style={{ display: 'block', marginBottom: 16, fontSize: 14 }}>
            Training Epochs (M3): <strong>{ep3}</strong>
            <input type="range" min={200} max={3000} step={100} value={ep3}
              onChange={e => setEp3(+e.target.value)}
              style={{ width: '100%' }} />
          </label>
        </div>

        {/* --- MAIN CONTENT (RIGHT) --- */}
        <div style={{ flex: 1 }}>
          {/* --- THREE MODEL COLUMNS --- */}
          <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap' }}>
            {/* COLUMN 1: MODEL 1 (Linear Layer) */}
            <div style={{ flex: 1, minWidth: 350 }}>
              <h2 style={{ margin: '0 0 4px', fontSize: 16 }}>1. Linear Layer</h2>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                <button style={{ ...btnStyle, background: training1 || model1.trained ? '#e9ecef' : '#007bff', color: training1 || model1.trained ? '#6c757d' : '#fff' }}
                  onClick={trainModel1} disabled={training1 || model1.trained}>
                  {training1 ? 'Training...' : '▶️ Train Model 1'}
                </button>
                <button style={{ ...btnStyle, background: '#fff' }} onClick={resetModel1}>🔄 Reset</button>
              </div>
              {buildPlot(gridPreds1, getTitle1())}
              <div style={metricsStyle('#d1ecf1', '#bee5eb')}>
                <strong>📉 Loss (Error Rate):</strong> {loss1.toFixed(4)}{'\n\n'}
                <strong>The Only Two Weights in the Brain:</strong>{'\n'}
                • Weight 1: {model1.W[0][0].toFixed(4)}{'\n'}
                • Weight 2: {model1.W[1][0].toFixed(4)}{'\n'}
                • Bias: {model1.b[0][0].toFixed(4)}
              </div>
            </div>

            {/* COLUMN 2: MODEL 2 (Deep Net No ReLU) */}
            <div style={{ flex: 1, minWidth: 350 }}>
              <h2 style={{ margin: '0 0 4px', fontSize: 16 }}>2. Deep Net (No ReLU)</h2>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                <button style={{ ...btnStyle, background: training2 || model2.trained ? '#e9ecef' : '#ffc107', color: training2 || model2.trained ? '#6c757d' : '#000' }}
                  onClick={trainModel2} disabled={training2 || model2.trained}>
                  {training2 ? 'Training...' : '▶️ Train Model 2'}
                </button>
                <button style={{ ...btnStyle, background: '#fff' }} onClick={resetModel2}>🔄 Reset</button>
              </div>
              {buildPlot(gridPreds2, getTitle2())}
              <div style={metricsStyle('#fff3cd', '#ffc107')}>
                <strong>📉 Loss (Error Rate):</strong> {loss2.toFixed(4)}{'\n\n'}
                <strong>🔄 Real-time Multiplication Collapse:</strong>{'\n'}
                {renderCollapseInfo()}
              </div>
            </div>

            {/* COLUMN 3: MODEL 3 (Deep Net + ReLU) */}
            <div style={{ flex: 1, minWidth: 350 }}>
              <h2 style={{ margin: '0 0 4px', fontSize: 16 }}>3. Deep Net (+ ReLU)</h2>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                <button style={{ ...btnStyle, background: training3 || model3.trained ? '#e9ecef' : '#28a745', color: training3 || model3.trained ? '#6c757d' : '#fff' }}
                  onClick={trainModel3} disabled={training3 || model3.trained}>
                  {training3 ? 'Training...' : '▶️ Train Model 3'}
                </button>
                <button style={{ ...btnStyle, background: '#fff' }} onClick={resetModel3}>🔄 Reset</button>
              </div>
              {buildPlot(gridPreds3, getTitle3())}
              <div style={metricsStyle('#d4edda', '#28a745')}>
                <strong>📉 Loss (Error Rate):</strong> {loss3.toFixed(4)}{'\n\n'}
                <strong>🛡️ Why doesn&apos;t Model 3 Collapse?</strong>{'\n'}
                Unlike Model 2, Model 3 installs a <strong>ReLU Wall</strong> between every layer.{'\n\n'}
                Because the ReLU formula checks every intermediate tracking number and cuts negative values off to absolute zero, <strong>the continuous chain of multiplication is broken.</strong> You can no longer pre-multiply Layer 1 by Layer 2 because the ReLU filter sits squarely between them. This prevents the mathematical simplification entirely, preserving your hidden layers so they can fold into a perfect circle!
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
