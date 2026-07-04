# Neural Network Experiments - Interactive Proofs

4 interactive browser experiments that visually prove core neural network concepts. Built from scratch with no ML frameworks — just raw math running live in your browser.

## Play Online
https://rishi-eagv5-s1.netlify.app/

## Experiments

**S1-1: Can a computer learn to draw a circle?**
A linear model can only draw straight lines. Add one ReLU hidden layer and it folds space to capture a circular boundary. Train both models side by side and see the difference.

**S1-2: Does stacking more layers make AI smarter?**
5 linear layers with no activation collapse into a single line — mathematically identical to 1 layer. Add ReLU between them and depth actually works. Includes a live matrix collapse visualization.

**S1-3: Can AI figure out word meanings without being told?**
Train a tiny model to predict the next word in a synthetic grammar. It was never told what "cat" or "apple" means, yet animals cluster together and fruits cluster together. Emergent similarity from prediction alone.

**S1-4: Why does AI fail with too little data?**
Give a powerful model 20 datapoints and it memorizes (cheats). Give it 2000 and it's forced to actually learn the pattern. The generalization gap chart proves that data is everything.

## Tech Stack

- React + TypeScript + Vite
- Plotly.js (react-plotly.js) for interactive charts
- React Router for navigation
- All neural network math implemented from scratch (no numpy, no PyTorch)
- Deployed as a static site on Netlify

## Run Locally

```bash
npm install
npm run dev
```

## Build for Production

```bash
npm run build
```

Output goes to `dist/` — upload that folder to any static host (Netlify, Vercel, GitHub Pages).

## Project Structure

```
src/
  App.tsx          Landing page
  theme.ts         Shared design variables
  index.css        Global typography reset
  utils/
    math.ts        Shared math (sigmoid, relu, softmax, seeded random)
  pages/
    S1_1.tsx       Linear vs ReLU boundaries
    S1_2.tsx       Depth without activation
    S1_3.tsx       Embedding clustering
    S1_4.tsx       Memorization vs generalization
```
