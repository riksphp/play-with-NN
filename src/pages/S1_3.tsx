import { useState, useCallback, useRef } from 'react'
import Plot from 'react-plotly.js'
import { Link } from 'react-router-dom'
import { SeededRandom, softmax } from '../utils/math'

// --- VOCABULARY ---
const animals = ['cat', 'dog', 'cow', 'lion', 'tiger']
const verbs = ['eat', 'chase', 'see', 'like']
const fruits = ['apple', 'mango', 'banana', 'orange']
const vocab = [...animals, ...verbs, ...fruits]
const vocabSize = vocab.length

const wordToIdx: Record<string, number> = {}
vocab.forEach((w, i) => { wordToIdx[w] = i })

function getCategory(word: string): string {
  if (animals.includes(word)) return 'Animal'
  if (verbs.includes(word)) return 'Verb'
  return 'Fruit'
}
const colorMap: Record<string, string> = { Animal: 'red', Verb: 'green', Fruit: 'blue' }

// --- GENERATE TRAINING PAIRS & READABLE SENTENCES ---
function generateGrammarPairs(): { pairs: [number, number][]; sentences: string[] } {
  const pairs: [number, number][] = []
  const sentenceSet = new Set<string>()

  // Rule 1: Animals EAT/LIKE Fruits
  for (const a of animals) {
    for (const v of ['eat', 'like']) {
      for (const f of fruits) {
        sentenceSet.add(`${a} ${v} ${f}`)
        pairs.push([wordToIdx[a], wordToIdx[v]])
        pairs.push([wordToIdx[v], wordToIdx[f]])
        pairs.push([wordToIdx[f], wordToIdx[v]])
        pairs.push([wordToIdx[v], wordToIdx[a]])
      }
    }
  }
  // Rule 2: Animals CHASE/SEE/LIKE other Animals
  for (const a1 of animals) {
    for (const v of ['chase', 'see', 'like']) {
      for (const a2 of animals) {
        if (a1 !== a2) {
          sentenceSet.add(`${a1} ${v} ${a2}`)
          pairs.push([wordToIdx[a1], wordToIdx[v]])
          pairs.push([wordToIdx[v], wordToIdx[a2]])
          pairs.push([wordToIdx[a2], wordToIdx[v]])
          pairs.push([wordToIdx[v], wordToIdx[a1]])
        }
      }
    }
  }
  const sentences = Array.from(sentenceSet).sort()
  return { pairs, sentences }
}

const { pairs: trainPairs, sentences: readableSentences } = generateGrammarPairs()

// --- INITIALIZE WEIGHTS ---
function initWeights(seed: number) {
  const rng = new SeededRandom(seed)
  const E = Array.from({ length: vocabSize }, () => [rng.randn() * 0.4, rng.randn() * 0.4])
  const W = Array.from({ length: 2 }, () => Array.from({ length: vocabSize }, () => rng.randn() * 0.4))
  return { E, W }
}

export default function S1_3() {
  const [lr, setLr] = useState(0.1)
  const [epochs, setEpochs] = useState(1200)
  const [batchSize, setBatchSize] = useState(32)
  const [embeddings, setEmbeddings] = useState<number[][] | null>(null)
  const [training, setTraining] = useState(false)
  const [trained, setTrained] = useState(false)
  const [status, setStatus] = useState<string>('Standby. Click the button to launch training.')
  const [currentLoss, setCurrentLoss] = useState<number | null>(null)
  const [plotTitle, setPlotTitle] = useState('Initial State (Words Completely Scrambled)')
  const [labGuideOpen, setLabGuideOpen] = useState(true)
  const [datasetOpen, setDatasetOpen] = useState(false)
  const cancelRef = useRef(false)

  // Initialize embeddings for display on first render
  const [initialE] = useState(() => initWeights(7).E)

  const displayEmbeddings = embeddings || initialE

  const train = useCallback(() => {
    setTraining(true)
    setTrained(false)
    cancelRef.current = false
    setStatus('Training...')
    setCurrentLoss(null)

    const { E, W } = initWeights(7)
    // Adam state
    const mE = Array.from({ length: vocabSize }, () => [0, 0])
    const vE = Array.from({ length: vocabSize }, () => [0, 0])
    const mW = Array.from({ length: 2 }, () => new Array(vocabSize).fill(0))
    const vW = Array.from({ length: 2 }, () => new Array(vocabSize).fill(0))
    let adamT = 0
    const beta1 = 0.9, beta2 = 0.999, eps = 1e-8

    const stepInterval = Math.max(1, Math.floor(epochs / 15))
    let epoch = 0

    function runEpochBatch() {
      if (cancelRef.current || epoch >= epochs) {
        // Training finished
        setEmbeddings(E.map(row => [...row]))
        setTrained(true)
        setTraining(false)
        setPlotTitle('Training Finished! Beautiful Emergent Clusters.')
        setStatus('Training complete!')
        return
      }

      // Run a few epochs per frame for performance
      const batchEnd = Math.min(epoch + stepInterval, epochs)
      let lossAccum = 0

      for (let ep = epoch; ep < batchEnd; ep++) {
        // Shuffle indices
        const indices = Array.from({ length: trainPairs.length }, (_, i) => i)
        for (let i = indices.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [indices[i], indices[j]] = [indices[j], indices[i]]
        }

        let epochLoss = 0

        for (let bStart = 0; bStart < indices.length; bStart += batchSize) {
          const batch = indices.slice(bStart, bStart + batchSize)
          const gradE = Array.from({ length: vocabSize }, () => [0, 0])
          const gradW = Array.from({ length: 2 }, () => new Array(vocabSize).fill(0))

          for (const idx of batch) {
            const [currIdx, targetIdx] = trainPairs[idx]
            const h = E[currIdx]
            const logits = Array.from({ length: vocabSize }, (_, j) => h[0] * W[0][j] + h[1] * W[1][j])
            const probs = softmax(logits)

            epochLoss -= Math.log(probs[targetIdx] + 1e-15)

            const dLogits = probs.map((p, j) => p - (j === targetIdx ? 1 : 0))

            for (let j = 0; j < vocabSize; j++) {
              gradW[0][j] += h[0] * dLogits[j]
              gradW[1][j] += h[1] * dLogits[j]
            }
            const dh0 = dLogits.reduce((s, d, j) => s + d * W[0][j], 0)
            const dh1 = dLogits.reduce((s, d, j) => s + d * W[1][j], 0)
            gradE[currIdx][0] += dh0
            gradE[currIdx][1] += dh1
          }

          const bs = batch.length
          adamT++

          for (let i = 0; i < vocabSize; i++) {
            for (let d = 0; d < 2; d++) {
              const g = gradE[i][d] / bs
              mE[i][d] = beta1 * mE[i][d] + (1 - beta1) * g
              vE[i][d] = beta2 * vE[i][d] + (1 - beta2) * g * g
              const mh = mE[i][d] / (1 - Math.pow(beta1, adamT))
              const vh = vE[i][d] / (1 - Math.pow(beta2, adamT))
              E[i][d] -= lr * mh / (Math.sqrt(vh) + eps)
            }
          }
          for (let r = 0; r < 2; r++) {
            for (let j = 0; j < vocabSize; j++) {
              const g = gradW[r][j] / bs
              mW[r][j] = beta1 * mW[r][j] + (1 - beta1) * g
              vW[r][j] = beta2 * vW[r][j] + (1 - beta2) * g * g
              const mh = mW[r][j] / (1 - Math.pow(beta1, adamT))
              const vh = vW[r][j] / (1 - Math.pow(beta2, adamT))
              W[r][j] -= lr * mh / (Math.sqrt(vh) + eps)
            }
          }
        }

        lossAccum = epochLoss / trainPairs.length
      }

      // Update visualization
      setEmbeddings(E.map(row => [...row]))
      setCurrentLoss(lossAccum)
      setPlotTitle(`Training Active... Iteration ${batchEnd}/${epochs}`)
      epoch = batchEnd

      requestAnimationFrame(runEpochBatch)
    }

    requestAnimationFrame(runEpochBatch)
  }, [lr, epochs, batchSize])

  const reset = () => {
    cancelRef.current = true
    setEmbeddings(null)
    setTrained(false)
    setTraining(false)
    setStatus('Standby. Click the button to launch training.')
    setCurrentLoss(null)
    setPlotTitle('Initial State (Words Completely Scrambled)')
  }

  // --- NEAREST NEIGHBOR COMPUTATION ---
  const nearestNeighbors = trained && embeddings ? vocab.map((word, i) => {
    let minDist = Infinity, closest = ''
    for (let j = 0; j < vocabSize; j++) {
      if (i === j) continue
      const d = Math.sqrt((embeddings[i][0] - embeddings[j][0]) ** 2 + (embeddings[i][1] - embeddings[j][1]) ** 2)
      if (d < minDist) { minDist = d; closest = vocab[j] }
    }
    const ok = getCategory(word) === getCategory(closest)
    return { word, closest, ok }
  }) : null

  // --- PLOT DATA ---
  const plotData = displayEmbeddings ? (['Animal', 'Verb', 'Fruit'] as const).map(cat => ({
    x: vocab.filter(w => getCategory(w) === cat).map(w => displayEmbeddings[wordToIdx[w]][0]),
    y: vocab.filter(w => getCategory(w) === cat).map(w => displayEmbeddings[wordToIdx[w]][1]),
    text: vocab.filter(w => getCategory(w) === cat).map(w => `<b>${w}</b>`),
    mode: 'markers+text' as const,
    type: 'scatter' as const,
    name: cat,
    textposition: 'top center' as const,
    marker: { size: 14, color: colorMap[cat], line: { width: 1.5, color: 'black' } },
  })) : []

  // Dynamic axis range
  const margin = 0.5
  const allX = displayEmbeddings ? displayEmbeddings.map(e => e[0]) : [0]
  const allY = displayEmbeddings ? displayEmbeddings.map(e => e[1]) : [0]
  const xMin = Math.min(...allX) - margin
  const xMax = Math.max(...allX) + margin
  const yMin = Math.min(...allY) - margin
  const yMax = Math.max(...allY) + margin

  // Dataset display - split into 4 columns
  const chunkSize = Math.ceil(readableSentences.length / 4)
  const cols = [
    readableSentences.slice(0, chunkSize),
    readableSentences.slice(chunkSize, chunkSize * 2),
    readableSentences.slice(chunkSize * 2, chunkSize * 3),
    readableSentences.slice(chunkSize * 3),
  ]

  return (
    <div style={{ padding: 20, maxWidth: 1400, margin: '0 auto' }}>
      <Link to="/" style={{ color: '#666', textDecoration: 'none', fontSize: 14 }}>← Back to Menu</Link>
      <h1 style={{ marginTop: 10 }}>🧲 S1-3: Emergent Embeddings from Scratch</h1>

      {/* --- LAB GUIDE EXPANDER --- */}
      <div style={{ border: '1px solid #ddd', borderRadius: 8, marginBottom: 20 }}>
        <button
          onClick={() => setLabGuideOpen(!labGuideOpen)}
          style={{
            width: '100%', textAlign: 'left', padding: '12px 16px',
            background: '#f8f9fa', border: 'none', cursor: 'pointer',
            fontWeight: 600, fontSize: 15, borderRadius: labGuideOpen ? '8px 8px 0 0' : 8
          }}
        >
          {labGuideOpen ? '▼' : '▶'} 🏫 Read the Lab Guide: How does an AI learn word meanings with zero human help?
        </button>
        {labGuideOpen && (
          <div style={{ padding: '16px 24px', lineHeight: 1.7 }}>
            <h3>🕵️‍♂️ The High School Clique Analogy</h3>
            <p>
              Imagine you are a detective dropped into a foreign high school. You don't speak their language, you don't know anyone's names, and you have no idea who they are.
              Your boss gives you one task: <strong>Group the students into their real-life friend circles (cliques) just by watching where they stand in line.</strong>
            </p>
            <p>
              This is exactly how the AI starts. The words are the students. The AI doesn't know that a <code>cat</code> has fur or that a <code>mango</code> is a sweet fruit. To the AI, they are just blank, meaningless name tags scattered randomly across a blank room.
            </p>

            <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

            <h3>🔍 What is "Symmetric Context"?</h3>
            <p>
              Because you don't speak the language, you can't interview the students. Instead, you sit in the back of the cafeteria and watch the seating patterns. You notice sentences like:
            </p>
            <ul>
              <li><em>"...chased the <strong>cat</strong> yesterday..."</em></li>
              <li><em>"...chased the <strong>dog</strong> yesterday..."</em></li>
              <li><em>"...chased the <strong>cow</strong> yesterday..."</em></li>
            </ul>
            <p>
              <strong>"Symmetric Context"</strong> just means looking at the words immediately to the left and right of our target student. Even though you don't know what a <code>cat</code>, <code>dog</code>, or <code>cow</code> is, you notice they all tend to stand next to words like <code>chased</code>, <code>see</code>, or <code>run</code>. You notice <code>apple</code> and <code>mango</code> never stand next to <code>chased</code>, but they always stand next to <code>eat</code>.
            </p>

            <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

            <h3>🧲 How the "Magnetic Tug" Automatically Creates Meanings</h3>
            <p>
              Every time the AI reads a sentence, it tries to play a guessing game: <em>"If I am looking at the word 'chased', who is most likely standing next to me?"</em>
            </p>
            <p>
              Initially, the AI guesses randomly and fails miserably. The training math steps in and penalizes the AI, saying: <em>"Wrong! 'Apple' doesn't belong next to 'chased'. Move 'apple' away, and pull 'cat' closer to 'chased'!"</em>
            </p>
            <ul>
              <li>Because <code>cat</code> needs to sit next to <code>chased</code>, it gets pulled toward it.</li>
              <li>Because <code>dog</code> <em>also</em> needs to sit next to <code>chased</code>, it gets pulled toward the exact same spot.</li>
              <li>Because <code>cow</code> <em>also</em> needs to sit next to <code>chased</code>, it gets pulled there too.</li>
            </ul>
            <p>
              <strong>The Side Effect is the Magic:</strong> The AI is never told to make the animals friends with each other. It is only told to make them friends with the word <code>chased</code>. However, because they are all trying to get close to the exact same word, <strong>they accidentally end up bumping into each other.</strong> Over 1,200 rounds, this continuous gravitational pull forces all the animals to migrate into the same corner of the map, while fruits fly to another corner entirely. Cliques form themselves out of absolute chaos!
            </p>
          </div>
        )}
      </div>

      <hr style={{ margin: '20px 0', border: 'none', borderTop: '1px solid #eee' }} />

      {/* --- DATASET INSPECTOR --- */}
      <div style={{ border: '1px solid #ddd', borderRadius: 8, marginBottom: 20 }}>
        <button
          onClick={() => setDatasetOpen(!datasetOpen)}
          style={{
            width: '100%', textAlign: 'left', padding: '12px 16px',
            background: '#f8f9fa', border: 'none', cursor: 'pointer',
            fontWeight: 600, fontSize: 15, borderRadius: datasetOpen ? '8px 8px 0 0' : 8
          }}
        >
          {datasetOpen ? '▼' : '▶'} 📁 Inspect Synthetic Training Dataset (Sentences Used)
        </button>
        {datasetOpen && (
          <div style={{ padding: '16px 24px' }}>
            <p><strong>Total Generated Unique Sentences:</strong> <code>{readableSentences.length}</code> rows</p>
            <p><strong>Total Direct Training Token-Context Pairs:</strong> <code>{trainPairs.length}</code> relationships</p>
            <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
              {cols.map((col, ci) => (
                <pre key={ci} style={{ flex: '1 1 200px', fontSize: 12, background: '#f8f8f8', padding: 10, borderRadius: 4, maxHeight: 300, overflow: 'auto', margin: 0 }}>
                  {col.join('\n')}
                </pre>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* --- MAIN LAYOUT: SIDEBAR + CONTENT --- */}
      <div style={{ display: 'flex', gap: 30, marginTop: 20, flexWrap: 'wrap' }}>

        {/* --- SIDEBAR CONTROLS (LEFT) --- */}
        <div style={{ flex: '0 0 260px', background: '#f8f9fa', padding: 20, borderRadius: 8, border: '1px solid #e0e0e0' }}>
          <h3 style={{ marginTop: 0 }}>⚙️ Training Dials</h3>

          <label style={{ display: 'block', marginBottom: 4, fontWeight: 500 }}>🏃 Learning Rate: {lr.toFixed(2)}</label>
          <input
            type="range" min={0.05} max={2.0} step={0.05} value={lr}
            onChange={e => setLr(+e.target.value)}
            disabled={training}
            style={{ width: '100%', marginBottom: 16 }}
          />

          <label style={{ display: 'block', marginBottom: 4, fontWeight: 500 }}>⏳ Total Training Rounds: {epochs}</label>
          <input
            type="range" min={100} max={2000} step={100} value={epochs}
            onChange={e => setEpochs(+e.target.value)}
            disabled={training}
            style={{ width: '100%', marginBottom: 16 }}
          />

          <label style={{ display: 'block', marginBottom: 4, fontWeight: 500 }}>📦 Batch Size: {batchSize}</label>
          <input
            type="range" min={1} max={128} step={1} value={batchSize}
            onChange={e => setBatchSize(+e.target.value)}
            disabled={training}
            style={{ width: '100%', marginBottom: 16 }}
          />
        </div>

        {/* --- MAIN CONTENT (CENTER-RIGHT) --- */}
        <div style={{ flex: 1, minWidth: 600 }}>

          {/* PLOT */}
          <Plot
            data={plotData}
            layout={{
              title: plotTitle,
              xaxis: { range: [xMin, xMax], title: 'Embedding X Coordinate' },
              yaxis: { range: [yMin, yMax], title: 'Embedding Y Coordinate' },
              width: 650, height: 500,
              margin: { l: 50, r: 20, t: 50, b: 50 },
              showlegend: true,
              shapes: [
                { type: 'line', x0: xMin, y0: 0, x1: xMax, y1: 0, line: { color: 'LightGray', width: 1, dash: 'dash' } },
                { type: 'line', x0: 0, y0: yMin, x1: 0, y1: yMax, line: { color: 'LightGray', width: 1, dash: 'dash' } },
              ]
            }}
            config={{ responsive: true }}
          />

          {/* CONTROLS ROW */}
          <div style={{ display: 'flex', gap: 10, marginTop: 16, alignItems: 'center' }}>
            <h3 style={{ margin: 0 }}>🚀 Operational Controls</h3>
            <button
              onClick={train}
              disabled={training || trained}
              style={{
                padding: '10px 20px', fontSize: 15, cursor: training || trained ? 'not-allowed' : 'pointer',
                background: training || trained ? '#ccc' : '#4CAF50', color: '#fff',
                border: 'none', borderRadius: 6, fontWeight: 600
              }}
            >
              {training ? 'Training...' : '▶️ Train Next-Token Prediction'}
            </button>
            <button
              onClick={reset}
              style={{
                padding: '10px 20px', fontSize: 15, cursor: 'pointer',
                background: '#ff9800', color: '#fff', border: 'none', borderRadius: 6, fontWeight: 600
              }}
            >
              🔄 Reset Coordinates
            </button>
          </div>

          {/* METRICS / STATUS */}
          <div style={{ marginTop: 16, padding: 14, background: training ? '#fff3cd' : trained ? '#d4edda' : '#e8f4fd', borderRadius: 8, border: '1px solid #ddd' }}>
            {training && currentLoss !== null && (
              <p style={{ margin: 0 }}><strong>📉 Live Training Loss:</strong> <code>{currentLoss.toFixed(4)}</code></p>
            )}
            {!training && !trained && (
              <p style={{ margin: 0 }}><strong>Status:</strong> {status}<br /><br />Click the button above to launch training.</p>
            )}
            {trained && <p style={{ margin: 0 }}><strong>Status:</strong> Training complete!</p>}
          </div>

          {/* NEAREST NEIGHBOR PROOF */}
          {nearestNeighbors && (
            <div style={{ marginTop: 20, padding: 16, background: '#f0fff0', borderRadius: 8, border: '1px solid #c3e6cb' }}>
              <h3 style={{ marginTop: 0 }}>🔍 Nearest Neighbor Proof</h3>
              <p>The computer calculated the straight-line distance from each word to every other word on the map:</p>
              <ul style={{ listStyle: 'none', padding: 0, columns: 2, columnGap: 30 }}>
                {nearestNeighbors.map(({ word, closest, ok }) => (
                  <li key={word} style={{ marginBottom: 4 }}>
                    Closest word to <strong>{word}</strong> is <strong>{closest}</strong> {ok ? '✅' : '❌'}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
