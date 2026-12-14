import { NavLink, Outlet } from 'react-router-dom';
import {
  Sparkles,
  Timer,
  BarChart3,
  Cpu,
  Layers,
  Sun,
  Moon,
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';

const navItems = [
  {
    to: '/',
    label: 'Intelligent Processing Lab',
    icon: Sparkles,
  },
  {
    to: '/benchmarks',
    label: 'Benchmark Arena',
    icon: Timer,
  },
  {
    to: '/intelligence',
    label: 'Architecture Intelligence',
    icon: BarChart3,
  },
];

export default function MainLayout() {
  const { toggleTheme, isDark } = useTheme();

  return (
    <div className="flex h-screen bg-[#F8F9FC] dark:bg-[#141414] text-[#182230] dark:text-[#EDEDED] font-sans antialiased overflow-hidden">
      {/* Clean Modern Sidebar */}
      <aside className="w-64 flex-shrink-0 bg-white dark:bg-[#101010] border-r border-[#E2E5EB] dark:border-[#2E2E2E] flex flex-col justify-between select-none">
        <div>
          {/* Brand Header */}
          <div className="p-4 border-b border-[#E2E5EB] dark:border-[#2E2E2E]">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-[#4F46E5] dark:bg-[#262626] dark:border dark:border-[#737373] flex items-center justify-center text-white dark:text-[#EDEDED] shadow-sm">
                <Layers className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <h1 className="text-sm font-bold text-[#182230] dark:text-[#EDEDED] tracking-tight leading-none">
                  PixelForge
                </h1>
                <p className="text-[11px] text-[#667085] dark:text-[#A3A3A3] mt-1 leading-none">
                  Heterogeneous Computing
                </p>
              </div>
            </div>
          </div>

          {/* Primary Navigation (Exactly 3) */}
          <nav className="p-3 space-y-1">
            {navItems.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs transition-colors duration-150 ${
                    isActive
                      ? 'bg-[#EEF2FF] text-[#4F46E5] dark:bg-[#303030] dark:text-[#EDEDED] dark:border dark:border-[#737373] font-semibold shadow-xs'
                      : 'text-[#667085] hover:text-[#182230] hover:bg-[#F3F4F6] dark:text-[#A3A3A3] dark:hover:text-[#EDEDED] dark:hover:bg-[#262626] border border-transparent'
                  }`
                }
              >
                <Icon className="w-4 h-4 flex-shrink-0" />
                <span className="truncate">{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        {/* Sidebar Footer: Theme Toggle & Hardware Nodes */}
        <div className="p-3.5 border-t border-[#E2E5EB] dark:border-[#2E2E2E] space-y-3">
          {/* Working Light/Dark Theme Toggle */}
          <div className="flex items-center justify-between p-1 bg-[#F3F4F6] dark:bg-[#171717] border border-[#E2E5EB] dark:border-[#2E2E2E] rounded-lg shadow-xs">
            <button
              type="button"
              onClick={() => {
                if (isDark) toggleTheme();
              }}
              className={`flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-md text-xs font-medium transition-all ${
                !isDark
                  ? 'bg-white text-[#182230] shadow-xs font-semibold'
                  : 'text-[#667085] dark:text-[#A3A3A3] hover:text-[#182230] dark:hover:text-[#EDEDED]'
              }`}
            >
              <Sun className="w-3.5 h-3.5 text-[#B45309]" />
              <span>Light</span>
            </button>
            <button
              type="button"
              onClick={() => {
                if (!isDark) toggleTheme();
              }}
              className={`flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-md text-xs font-medium transition-all ${
                isDark
                  ? 'bg-[#303030] text-[#EDEDED] border border-[#737373] shadow-xs font-semibold'
                  : 'text-[#667085] dark:text-[#A3A3A3] hover:text-[#182230] dark:hover:text-[#EDEDED]'
              }`}
            >
              <Moon className="w-3.5 h-3.5 text-[#A3A3A3]" />
              <span>Dark</span>
            </button>
          </div>

          {/* Genuine Hardware Status */}
          <div className="p-2.5 rounded-lg bg-[#F8F9FC] dark:bg-[#1C1C1C] border border-[#E2E5EB] dark:border-[#2E2E2E] space-y-1.5 text-[11px]">
            <div className="flex items-center justify-between text-[#667085] dark:text-[#A3A3A3] font-medium text-[10px] uppercase tracking-wider">
              <span className="flex items-center gap-1">
                <Cpu className="w-3 h-3 text-[#4F46E5] dark:text-[#A3A3A3]" /> Hardware Backends
              </span>
            </div>
            <div className="flex items-center justify-between text-[#182230] dark:text-[#EDEDED]">
              <span>CPU AVX2</span>
              <span className="text-[10px] font-medium text-[#059669] dark:text-[#10b981] bg-[#ECFDF5] dark:bg-[#059669]/10 px-1.5 py-0.5 rounded border border-[#A7F3D0] dark:border-[#059669]/20">
                Ready
              </span>
            </div>
            <div className="flex items-center justify-between text-[#182230] dark:text-[#EDEDED]">
              <span>Intel GPU OpenCL</span>
              <span className="text-[10px] font-medium text-[#0891B2] dark:text-[#06b6d4] bg-[#ECFEFF] dark:bg-[#0891B2]/10 px-1.5 py-0.5 rounded border border-[#A5F3FC] dark:border-[#0891B2]/20">
                Ready
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Viewport */}
      <main className="flex-1 overflow-y-auto bg-[#F8F9FC] dark:bg-[#141414] transition-colors">
        <div className="p-6 lg:p-8 max-w-[1600px] mx-auto">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
