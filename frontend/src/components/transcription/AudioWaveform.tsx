import { useEffect, useRef } from 'react'
import { useTheme } from '../../context/ThemeContext'

interface AudioWaveformProps {
  analyser: AnalyserNode | null
  isActive: boolean
  isPaused: boolean
}

export function AudioWaveform({ analyser, isActive, isPaused }: AudioWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const { resolvedTheme } = useTheme()

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let animationId = 0
    const dataArray = analyser ? new Uint8Array(analyser.frequencyBinCount) : new Uint8Array(32)

    const draw = () => {
      const width = canvas.width
      const height = canvas.height
      ctx.clearRect(0, 0, width, height)

      const barCount = 44
      const gap = 4
      const barWidth = Math.max(2, (width - gap * (barCount - 1)) / barCount)
      const centerY = height / 2

      if (analyser && isActive && !isPaused) {
        analyser.getByteFrequencyData(dataArray)
      } else {
        dataArray.fill(0)
      }

      const activeColor = resolvedTheme === 'dark' ? '#818cf8' : '#4f46e5'
      const idleColor = resolvedTheme === 'dark' ? '#334155' : '#cbd5e1'
      ctx.fillStyle = isActive && !isPaused ? activeColor : idleColor

      for (let i = 0; i < barCount; i++) {
        const binIndex = Math.min(
          dataArray.length - 1,
          Math.floor((i / barCount) * dataArray.length * 0.75)
        )
        const raw = isActive && !isPaused ? dataArray[binIndex] / 255 : 0
        const barHeight = Math.max(4, raw * (height - 8))
        const x = i * (barWidth + gap)
        const y = centerY - barHeight / 2

        ctx.beginPath()
        ctx.roundRect(x, y, barWidth, barHeight, Math.min(barWidth / 2, 4))
        ctx.fill()
      }

      if (isActive && !isPaused) {
        animationId = window.requestAnimationFrame(draw)
      }
    }

    draw()
    return () => {
      if (animationId) {
        window.cancelAnimationFrame(animationId)
      }
    }
  }, [analyser, isActive, isPaused, resolvedTheme])

  return (
    <div className="w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 dark:border-slate-800 dark:bg-slate-950/70">
      <canvas
        ref={canvasRef}
        width={640}
        height={64}
        className="h-14 w-full"
        aria-label="Live microphone audio waveform"
      />
    </div>
  )
}
