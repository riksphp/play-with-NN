import { Link } from 'react-router-dom'
import { theme } from './theme'

const experiments = [
  {
    path: '/s1-1',
    num: '01',
    question: 'Can a computer learn to draw a circle?',
    hook: 'A basic AI can only draw straight lines. Give it one special trick (called ReLU) and watch it bend its line into a perfect circle around your data — live, in front of you.',
    cta: 'Watch it try →',
    color: '#e63946',
  },
  {
    path: '/s1-2',
    num: '02',
    question: 'Does stacking more layers make AI smarter?',
    hook: 'Everyone says "deep learning" is powerful because it has many layers. But what if I told you 5 layers can secretly be equal to 1? This experiment exposes the illusion — and shows what actually makes depth work.',
    cta: 'See the illusion →',
    color: '#457b9d',
  },
  {
    path: '/s1-3',
    num: '03',
    question: 'Can AI figure out that "cat" and "dog" are related — without being told?',
    hook: 'We give an AI a simple game: guess the next word. It has never seen a dictionary or been told what an animal is. Yet after training, it groups animals together and fruits together. All by itself.',
    cta: 'Watch words cluster →',
    color: '#2a9d8f',
  },
  {
    path: '/s1-4',
    num: '04',
    question: 'Why does AI fail with too little data?',
    hook: 'Give a powerful AI only 20 examples and it "cheats" — memorizing answers instead of learning rules. Give it 2000 and it has no choice but to actually understand. This is why people say "data is everything."',
    cta: 'See the proof →',
    color: '#e76f51',
  },
]

export default function App() {
  return (
    <div style={{ minHeight: '100vh', background: theme.bgPrimary, fontFamily: theme.fontFamily, fontWeight: theme.fontWeightNormal, fontSize: theme.fontSizeBase, color: theme.textPrimary }}>

      {/* HERO */}
      <div style={{ textAlign: 'center', padding: '80px 20px 50px', maxWidth: 700, margin: '0 auto' }}>
        <p style={{ fontSize: 13, textTransform: 'uppercase', letterSpacing: 2, color: theme.textMuted, marginBottom: 16 }}>Interactive Experiments</p>
        <h1 style={{ fontSize: '2.4rem', fontWeight: 700, lineHeight: 1.2, margin: '0 0 20px', color: theme.textPrimary }}>
          How does a machine actually learn?
        </h1>
        <p style={{ fontSize: '1.1rem', lineHeight: 1.7, color: theme.textSecondary, fontWeight: theme.fontWeightNormal, maxWidth: 580, margin: '0 auto' }}>
          No jargon. No math prerequisites. Just 4 live experiments you can run in your browser that reveal the core mechanics behind AI — things most engineers take years to internalize.
        </p>
      </div>

      {/* EXPERIMENT CARDS */}
      <div style={{ maxWidth: 860, margin: '0 auto', padding: '0 20px 80px' }}>
        {experiments.map((exp, idx) => (
          <Link
            key={exp.path}
            to={exp.path}
            style={{
              display: 'block',
              textDecoration: 'none',
              color: theme.textPrimary,
              border: `1px solid ${theme.border}`,
              borderRadius: 12,
              padding: '32px 36px',
              marginBottom: 20,
              transition: 'box-shadow 0.2s, border-color 0.2s',
              boxShadow: '0 1px 3px rgba(0,0,0,0.04)',
              position: 'relative',
              overflow: 'hidden',
            }}
            onMouseEnter={e => {
              (e.currentTarget as HTMLElement).style.boxShadow = '0 4px 20px rgba(0,0,0,0.08)';
              (e.currentTarget as HTMLElement).style.borderColor = exp.color;
            }}
            onMouseLeave={e => {
              (e.currentTarget as HTMLElement).style.boxShadow = '0 1px 3px rgba(0,0,0,0.04)';
              (e.currentTarget as HTMLElement).style.borderColor = theme.border;
            }}
          >
            <div style={{ display: 'flex', gap: 24, alignItems: 'flex-start' }}>
              <div style={{ fontSize: '2.8rem', fontWeight: 800, color: exp.color, opacity: 0.2, lineHeight: 1, minWidth: 60 }}>
                {exp.num}
              </div>
              <div style={{ flex: 1 }}>
                <h2 style={{ fontSize: '1.2rem', fontWeight: theme.fontWeightBold, margin: '0 0 8px', color: theme.textPrimary }}>
                  {exp.question}
                </h2>
                <p style={{ margin: '0 0 14px', color: theme.textSecondary, lineHeight: 1.7, fontSize: '0.95rem', fontWeight: theme.fontWeightNormal }}>
                  {exp.hook}
                </p>
                <span style={{ color: exp.color, fontWeight: theme.fontWeightMedium, fontSize: '0.9rem' }}>
                  {exp.cta}
                </span>
              </div>
            </div>
            {idx === 0 && (
              <div style={{ position: 'absolute', top: 12, right: 16, background: exp.color, color: '#fff', padding: '3px 10px', borderRadius: 12, fontSize: 11, fontWeight: 500 }}>
                Start here
              </div>
            )}
          </Link>
        ))}

        {/* FOOTER NOTE */}
        <p style={{ textAlign: 'center', color: theme.textMuted, fontSize: 13, marginTop: 40, lineHeight: 1.6 }}>
          Every experiment runs entirely in your browser. No sign-ups, no installations.<br />
          Built from scratch — no PyTorch, no TensorFlow — just raw math you can see.
        </p>
      </div>
    </div>
  )
}
