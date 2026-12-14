import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import MainLayout from './layouts/MainLayout';
import ProcessingLab from './pages/ProcessingLab';
import BenchmarkArena from './pages/BenchmarkArena';
import ArchitectureIntelligence from './pages/ArchitectureIntelligence';

export default function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<MainLayout />}>
            {/* 3 Core Pages */}
            <Route path="/" element={<ProcessingLab />} />
            <Route path="/benchmarks" element={<BenchmarkArena />} />
            <Route path="/intelligence" element={<ArchitectureIntelligence />} />

            {/* Legacy Clean Redirects */}
            <Route path="/processing" element={<Navigate to="/" replace />} />
            <Route path="/dashboard" element={<Navigate to="/intelligence" replace />} />
            <Route path="/analytics" element={<Navigate to="/intelligence" replace />} />
            <Route path="/reports" element={<Navigate to="/intelligence" replace />} />
            <Route path="/datasets" element={<Navigate to="/benchmarks" replace />} />
            <Route path="/advisor" element={<Navigate to="/" replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  );
}
