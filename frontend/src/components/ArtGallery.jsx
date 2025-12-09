import React, { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { 
  Search, 
  Filter, 
  Eye, 
  Calendar, 
  User, 
  Palette,
  CheckCircle, 
  XCircle,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Download,
  RefreshCw,
  Server,
  Database,
  Trash2 // ADDED: Import Trash icon
} from 'lucide-react'

function ArtGallery() {
  const navigate = useNavigate()
  const [analyses, setAnalyses] = useState([])
  const [loading, setLoading] = useState(true)
  const [expandedId, setExpandedId] = useState(null)
  const [searchTerm, setSearchTerm] = useState('')
  const [backendStatus, setBackendStatus] = useState('checking')

  // Fetch data from Flask backend
  useEffect(() => {
    fetchData()
  }, [])

  const fetchData = async () => {
    try {
      setLoading(true)
      setBackendStatus('connecting')
      
      const response = await fetch('http://localhost:5000/history?limit=50')
      
      if (response.ok) {
        const data = await response.json()
        
        if (data.success && data.analyses) {
          setAnalyses(data.analyses)
          setBackendStatus('connected')
        } else {
          setBackendStatus('error')
        }
      } else {
        setBackendStatus('error')
      }
    } catch (error) {
      console.error('Error fetching data:', error)
      setBackendStatus('error')
    } finally {
      setLoading(false)
    }
  }

  // NEW FUNCTION: Delete analysis from database
  const deleteAnalysis = async (analysisId) => {
    if (!window.confirm('Are you sure you want to delete this analysis? This action cannot be undone.')) {
      return
    }

    try {
      const response = await fetch(`http://localhost:5000/history/${analysisId}`, {
        method: 'DELETE'
      })
      
      const data = await response.json()
      
      if (data.success) {
        // Remove the deleted analysis from state
        setAnalyses(analyses.filter(analysis => analysis.id !== analysisId))
        alert('Analysis deleted successfully!')
      } else {
        alert(`Error: ${data.error}`)
      }
    } catch (error) {
      console.error('Delete failed:', error)
      alert('Failed to delete analysis. Please try again.')
    }
  }

  // Filter analyses based on search
  const filteredAnalyses = analyses.filter(analysis => {
    if (!searchTerm.trim()) return true
    
    const term = searchTerm.toLowerCase()
    const metadata = analysis.metadata || {}
    const filename = analysis.filename || ''
    
    return (
      metadata.artist?.toLowerCase().includes(term) ||
      metadata.title?.toLowerCase().includes(term) ||
      filename.toLowerCase().includes(term) ||
      metadata.uploaded_by?.toLowerCase().includes(term)
    )
  })

  // Toggle expanded view
  const toggleExpand = (id) => {
    setExpandedId(expandedId === id ? null : id)
  }

  // Format date
  const formatDate = (dateString) => {
    const date = new Date(dateString)
    return date.toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    })
  }

  // Authenticity badge
  const AuthenticityBadge = ({ analysis }) => {
    const prediction = analysis.prediction || {}
    const analysisData = analysis.analysis || {}
    const isAuthentic = prediction.is_authentic
    const score = prediction.authenticity_score || 0.5
    
    if (isAuthentic) {
      return (
        <div className="flex items-center space-x-2 px-3 py-1 bg-green-500/20 text-green-400 rounded-full">
          <CheckCircle size={14} />
          <span className="text-sm">Authentic ({Math.round(score * 100)}%)</span>
        </div>
      )
    } else {
      return (
        <div className="flex items-center space-x-2 px-3 py-1 bg-red-500/20 text-red-400 rounded-full">
          <XCircle size={14} />
          <span className="text-sm">Fake ({Math.round(score * 100)}%)</span>
        </div>
      )
    }
  }

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-64">
        <div className="loading-spinner"></div>
        <p className="mt-4 text-gray-400">Loading history from backend...</p>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 to-black p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h1 className="text-3xl font-bold text-white">Analysis History</h1>
              <p className="text-gray-400 mt-2">
                View all artwork analyses from the backend database
              </p>
            </div>
            
            <div className="flex items-center space-x-4">
              <div className={`flex items-center space-x-2 px-4 py-2 rounded-lg ${
                backendStatus === 'connected' ? 'bg-green-500/20 text-green-400' :
                backendStatus === 'error' ? 'bg-red-500/20 text-red-400' :
                'bg-yellow-500/20 text-yellow-400'
              }`}>
                <Server size={18} />
                <span className="text-sm">
                  {backendStatus === 'connected' ? 'Backend Connected' :
                   backendStatus === 'error' ? 'Connection Error' :
                   'Connecting...'}
                </span>
              </div>
              
              <button
                onClick={fetchData}
                className="flex items-center space-x-2 px-4 py-2 bg-gradient-to-r from-blue-600 to-purple-600 rounded-lg hover:from-blue-700 hover:to-purple-700"
              >
                <RefreshCw size={18} />
                <span>Refresh</span>
              </button>
            </div>
          </div>
          
          {/* Search */}
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400" size={20} />
            <input
              type="text"
              placeholder="Search analyses by artist, title, or filename..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-10 pr-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 text-white placeholder-gray-500"
            />
          </div>
          
          {/* Stats */}
          <div className="mt-6 grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-gray-800/30 rounded-xl p-4">
              <div className="flex items-center space-x-3">
                <Database className="text-blue-400" size={24} />
                <div>
                  <p className="text-sm text-gray-400">Total Analyses</p>
                  <p className="text-2xl font-bold">{analyses.length}</p>
                </div>
              </div>
            </div>
            
            <div className="bg-gray-800/30 rounded-xl p-4">
              <div className="flex items-center space-x-3">
                <CheckCircle className="text-green-400" size={24} />
                <div>
                  <p className="text-sm text-gray-400">Authentic</p>
                  <p className="text-2xl font-bold text-green-400">
                    {analyses.filter(a => a.prediction?.is_authentic).length}
                  </p>
                </div>
              </div>
            </div>
            
            <div className="bg-gray-800/30 rounded-xl p-4">
              <div className="flex items-center space-x-3">
                <AlertTriangle className="text-red-400" size={24} />
                <div>
                  <p className="text-sm text-gray-400">Fake</p>
                  <p className="text-2xl font-bold text-red-400">
                    {analyses.filter(a => !a.prediction?.is_authentic).length}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* History List */}
        <div className="space-y-4">
          {filteredAnalyses.map((analysis, index) => {
            const metadata = analysis.metadata || {}
            const prediction = analysis.prediction || {}
            const analysisData = analysis.analysis || {}
            const features = analysis.features || {}
            
            return (
              <div 
                key={analysis.id || index}
                className="bg-gray-800/30 rounded-xl overflow-hidden border border-gray-700/50 hover:border-gray-600 transition-colors"
              >
                {/* Main Row */}
                <div className="p-6">
                  <div className="flex items-start justify-between">
                    {/* Left side - Basic info */}
                    <div className="flex-1">
                      <div className="flex items-center space-x-3">
                        <div className="w-12 h-12 rounded-lg bg-gradient-to-br from-gray-900 to-black flex items-center justify-center border border-gray-700">
                          <Palette className="text-gray-400" size={24} />
                        </div>
                        <div>
                          <h3 className="text-lg font-bold text-white">
                            {metadata.title || 'Untitled'}
                          </h3>
                          <p className="text-gray-400">
                            by {metadata.artist || 'Unknown Artist'}
                          </p>
                          <div className="flex items-center space-x-4 mt-2 text-sm text-gray-500">
                            <span className="flex items-center space-x-1">
                              <Calendar size={14} />
                              <span>{formatDate(analysis.timestamp)}</span>
                            </span>
                            <span className="flex items-center space-x-1">
                              <User size={14} />
                              <span>{metadata.uploaded_by || 'Anonymous'}</span>
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                    
                    {/* Right side - Actions and verdict */}
                    <div className="flex flex-col items-end space-y-3">
                      <AuthenticityBadge analysis={analysis} />
                      
                      <div className="flex items-center space-x-2">
                        <button
                          onClick={() => toggleExpand(analysis.id || index)}
                          className="px-3 py-1 bg-gray-700 hover:bg-gray-600 rounded-lg text-sm flex items-center space-x-1"
                        >
                          {expandedId === (analysis.id || index) ? (
                            <>
                              <ChevronUp size={14} />
                              <span>Less</span>
                            </>
                          ) : (
                            <>
                              <ChevronDown size={14} />
                              <span>Details</span>
                            </>
                          )}
                        </button>
                        
                        <button
                          onClick={() => navigate(`/results/${analysis.id}`)}
                          className="px-3 py-1 bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 rounded-lg text-sm flex items-center space-x-1"
                        >
                          <Eye size={14} />
                          <span>View</span>
                        </button>
                        
                        {/* DELETE BUTTON - ADDED HERE */}
                        <button
                          onClick={() => deleteAnalysis(analysis.id)}
                          className="px-3 py-1 bg-gradient-to-r from-red-600 to-pink-600 hover:from-red-700 hover:to-pink-700 rounded-lg text-sm flex items-center space-x-1"
                          title="Delete analysis"
                        >
                          <Trash2 size={14} />
                          <span>Delete</span>
                        </button>
                      </div>
                    </div>
                  </div>
                  
                  {/* Quick info */}
                  <div className="mt-4 flex items-center space-x-4">
                    <div className="px-3 py-1 bg-gray-800/50 rounded text-sm">
                      <span className="text-gray-400">Medium: </span>
                      <span className="text-white">{metadata.medium || 'Unknown'}</span>
                    </div>
                    
                    <div className="px-3 py-1 bg-gray-800/50 rounded text-sm">
                      <span className="text-gray-400">Year: </span>
                      <span className="text-white">{metadata.year || 'Unknown'}</span>
                    </div>
                    
                    <div className="px-3 py-1 bg-gray-800/50 rounded text-sm">
                      <span className="text-gray-400">Filename: </span>
                      <span className="text-white">{analysis.filename || 'Unknown'}</span>
                    </div>
                    
                    <div className="px-3 py-1 bg-gray-800/50 rounded text-sm">
                      <span className="text-gray-400">Confidence: </span>
                      <span className={`font-medium ${
                        prediction.confidence > 0.8 ? 'text-green-400' :
                        prediction.confidence > 0.6 ? 'text-yellow-400' :
                        'text-red-400'
                      }`}>
                        {Math.round((prediction.confidence || 0.5) * 100)}%
                      </span>
                    </div>
                  </div>
                </div>
                
                {/* Expanded Details */}
                {expandedId === (analysis.id || index) && (
                  <div className="border-t border-gray-700/50 p-6 bg-gray-900/30">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Left Column - Analysis Results */}
                      <div>
                        <h4 className="font-bold mb-3 text-lg">Analysis Results</h4>
                        <div className="space-y-3">
                          <div>
                            <div className="text-sm text-gray-400">Verdict</div>
                            <div className={`text-xl font-bold ${
                              analysisData.verdict === 'AUTHENTIC' ? 'text-green-400' : 'text-red-400'
                            }`}>
                              {analysisData.verdict || 'UNKNOWN'}
                            </div>
                          </div>
                          
                          <div>
                            <div className="text-sm text-gray-400">Recommendation</div>
                            <div className="text-gray-300">{analysisData.recommendation || 'No recommendation'}</div>
                          </div>
                          
                          {analysisData.anomalies && analysisData.anomalies.length > 0 && (
                            <div>
                              <div className="text-sm text-gray-400 mb-2">Detected Anomalies</div>
                              <ul className="space-y-1">
                                {analysisData.anomalies.map((anomaly, idx) => (
                                  <li key={idx} className="text-red-400 text-sm">• {anomaly}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      </div>
                      
                      {/* Right Column - Features */}
                      <div>
                        <h4 className="font-bold mb-3 text-lg">Brushstroke Features</h4>
                        <div className="grid grid-cols-2 gap-3">
                          <div className="bg-gray-800/50 rounded p-3">
                            <div className="text-sm text-gray-400">Stroke Length</div>
                            <div className="font-bold">{features.stroke_length_mean?.toFixed(1) || 'N/A'}px</div>
                          </div>
                          
                          <div className="bg-gray-800/50 rounded p-3">
                            <div className="text-sm text-gray-400">Texture Energy</div>
                            <div className="font-bold">{features.texture_energy?.toFixed(3) || 'N/A'}</div>
                          </div>
                          
                          <div className="bg-gray-800/50 rounded p-3">
                            <div className="text-sm text-gray-400">Impasto Level</div>
                            <div className="font-bold">{features.impasto_level?.toFixed(3) || 'N/A'}</div>
                          </div>
                          
                          <div className="bg-gray-800/50 rounded p-3">
                            <div className="text-sm text-gray-400">Edge Sharpness</div>
                            <div className="font-bold">{features.edge_sharpness?.toFixed(1) || 'N/A'}</div>
                          </div>
                        </div>
                        
                        <div className="mt-4">
                          <button
                            onClick={() => {
                              console.log('Full analysis data:', analysis)
                              alert('Check browser console for full data')
                            }}
                            className="text-sm text-gray-400 hover:text-white"
                          >
                            View full JSON data in console
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )
          })}
          
          {/* Empty State */}
          {filteredAnalyses.length === 0 && (
            <div className="text-center py-16 bg-gray-800/30 rounded-xl">
              <div className="w-20 h-20 mx-auto mb-6 bg-gray-900 rounded-full flex items-center justify-center">
                <Search size={32} className="text-gray-400" />
              </div>
              <h3 className="text-xl font-bold mb-2">No analyses found</h3>
              <p className="text-gray-400 max-w-md mx-auto mb-6">
                {analyses.length === 0 
                  ? "No analyses in the database yet. Make sure your Flask backend is running."
                  : "No analyses match your search. Try different keywords."}
              </p>
              {analyses.length === 0 && (
                <button
                  onClick={fetchData}
                  className="px-6 py-3 bg-gradient-to-r from-blue-600 to-purple-600 rounded-lg font-medium"
                >
                  Retry Connection
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default ArtGallery