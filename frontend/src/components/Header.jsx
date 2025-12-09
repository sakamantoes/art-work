import React from 'react'
import { Link, useLocation } from 'react-router-dom'
import { Palette, Upload, BarChart3, GalleryThumbnails, Shield } from 'lucide-react'

function Header() {
  const location = useLocation()
  
  const navItems = [
    { path: '/', label: 'Dashboard', icon: <BarChart3 size={20} /> },
    { path: '/analyze', label: 'Analyze', icon: <Upload size={20} /> },
    { path: '/gallery', label: 'Gallery', icon: <GalleryThumbnails size={20} /> },
  ]
  
  return (
    <header className="glass-effect sticky top-0 z-50">
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <Link to="/" className="flex items-center space-x-3">
            <div className="p-2 bg-gradient-to-r from-blue-500 to-purple-600 rounded-lg">
              <Palette size={28} />
            </div>
            <div>
              <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-400 to-purple-400 bg-clip-text text-transparent">
                ArtAuth AI
              </h1>
              <p className="text-xs text-gray-300">Fake Art Detection System</p>
            </div>
          </Link>
          
          <nav className="hidden md:flex items-center space-x-1">
            {navItems.map((item) => (
              <Link
                key={item.path}
                to={item.path}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg transition-colors ${
                  location.pathname === item.path
                    ? 'bg-gradient-to-r from-blue-500/20 to-purple-500/20 text-white border border-blue-500/30'
                    : 'hover:bg-gray-800/50 text-gray-300'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </Link>
            ))}
          </nav>
          
          <div className="flex items-center space-x-4">
            <div className="hidden sm:flex items-center space-x-2 px-3 py-1 bg-gradient-to-r from-green-500/20 to-emerald-500/20 rounded-full">
              <Shield size={16} />
              <span className="text-sm font-medium">AI Protected</span>
            </div>
            <button className="px-4 py-2 bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 rounded-lg font-medium transition-all hover:scale-105">
              API Docs
            </button>
          </div>
        </div>
      </div>
    </header>
  )
}

export default Header