import React from 'react'
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom'
import Header from './components/Header'
import Dashboard from './components/Dashboard'
import UploadForm from './components/UploadForm'
import ArtGallery from './components/ArtGallery'
import Results from './components/Results'

function App() {
  return (
    <Router>
      <div className="min-h-screen bg-gradient-to-br from-gray-900 to-gray-800 text-white">
        <Header />
        <main className="container mx-auto px-4 py-8">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/analyze" element={<UploadForm />} />
            <Route path="/gallery" element={<ArtGallery />} />
            <Route path="/results/:id" element={<Results />} />
          </Routes>
        </main>
        <footer className="mt-12 py-6 text-center text-gray-400 border-t border-gray-700">
          <p>© 2024 Fake Art Detection AI • Protecting Artistic Integrity with AI</p>
          <p className="text-sm mt-2">Using Brushstroke Analysis & Deep Learning</p>
        </footer>
      </div>
    </Router>
  )
}

export default App