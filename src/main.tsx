import React from 'react'
import ReactDOM from 'react-dom/client'
import { HashRouter, Routes, Route } from 'react-router-dom'
import './index.css'
import App from './App'
import S1_1 from './pages/S1_1'
import S1_2 from './pages/S1_2'
import S1_3 from './pages/S1_3'
import S1_4 from './pages/S1_4'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <HashRouter>
      <Routes>
        <Route path="/" element={<App />} />
        <Route path="/s1-1" element={<S1_1 />} />
        <Route path="/s1-2" element={<S1_2 />} />
        <Route path="/s1-3" element={<S1_3 />} />
        <Route path="/s1-4" element={<S1_4 />} />
      </Routes>
    </HashRouter>
  </React.StrictMode>,
)
