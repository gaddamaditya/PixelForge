import { useEffect, useRef, useState } from 'react';
import type { Data, Layout, Config } from 'plotly.js-dist-min';
import { useTheme } from '../context/ThemeContext';

interface PlotlyChartProps {
  data: Data[] | any[];
  layout: Partial<Layout> | Record<string, any>;
  config?: Partial<Config> | Record<string, any>;
  className?: string;
  style?: React.CSSProperties;
}

export default function PlotlyChart({
  data,
  layout,
  config,
  className,
  style,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [plotly, setPlotly] = useState<any>(null);
  const { isDark } = useTheme();

  useEffect(() => {
    let mounted = true;
    import('plotly.js-dist-min').then((mod) => {
      if (mounted) {
        setPlotly(mod.default || mod);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (plotly && containerRef.current) {
      const mergedLayout: Partial<Layout> = {
        autosize: true,
        paper_bgcolor: isDark ? '#1C1C1C' : '#FFFFFF',
        plot_bgcolor: isDark ? '#1C1C1C' : '#FFFFFF',
        font: {
          family: 'Geist, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
          color: isDark ? '#A3A3A3' : '#667085',
          size: 11,
        },
        margin: { l: 55, r: 20, t: 35, b: 50 },
        ...layout,
      };

      const mergedConfig: Partial<Config> = {
        responsive: true,
        displayModeBar: false,
        ...config,
      };

      plotly.react(containerRef.current, data, mergedLayout, mergedConfig);
    }
  }, [plotly, data, layout, config, isDark]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (plotly && el) {
        plotly.purge(el);
      }
    };
  }, [plotly]);

  return (
    <div
      ref={containerRef}
      className={className || 'w-full h-full min-h-[280px]'}
      style={style}
    />
  );
}
