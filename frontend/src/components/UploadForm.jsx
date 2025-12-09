import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import axios from 'axios'
import { Upload, Image as ImageIcon, AlertCircle, Check, X } from 'lucide-react'

function UploadForm() {
  const navigate = useNavigate()
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [metadata, setMetadata] = useState({
    artist: '',
    title: '',
    year: '',
    medium: 'Oil on Canvas',
    uploaded_by: ''
  })
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0]
    if (!selectedFile) return

    // Validate file type
    const validTypes = ['image/jpeg', 'image/png', 'image/jpg', 'image/tiff', 'image/bmp']
    if (!validTypes.includes(selectedFile.type)) {
      setError('Please upload a valid image file (JPEG, PNG, TIFF, BMP)')
      return
    }

    // Validate file size (16MB)
    if (selectedFile.size > 16 * 1024 * 1024) {
      setError('File size must be less than 16MB')
      return
    }

    setFile(selectedFile)
    setError('')
    
    // Create preview
    const reader = new FileReader()
    reader.onloadend = () => {
      setPreview(reader.result)
    }
    reader.readAsDataURL(selectedFile)
  }

  const handleMetadataChange = (e) => {
    const { name, value } = e.target
    setMetadata(prev => ({
      ...prev,
      [name]: value
    }))
  }

// In your UploadForm component, change the success handler:
const handleSubmit = async (e) => {
  e.preventDefault()
  if (!file) {
    setError('Please select an image file')
    return
  }

  setLoading(true)
  setError('')
  setResult(null)

  const formData = new FormData()
  formData.append('file', file)
  Object.keys(metadata).forEach(key => {
    if (metadata[key]) {
      formData.append(key, metadata[key])
    }
  })

  try {
    // Make sure you're using the correct endpoint
    const response = await axios.post('http://localhost:5000/analyze', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    })
    
    console.log("✅ Upload response:", response.data)
    
    if (response.data.success) {
      // Store the analysis ID properly
      const analysisId = response.data.analysis_id || response.data.result?.id
      
      if (analysisId) {
        // Navigate with the correct ID
        navigate(`/results/${analysisId}`)
      } else {
        // If no ID, navigate to gallery
        navigate('/gallery')
        alert('Analysis completed! Check the gallery for results.')
      }
    } else {
      setError(response.data.error || 'Analysis failed')
    }
  } catch (err) {
    console.error('Upload error details:', err)
    setError(err.response?.data?.error || 'Failed to analyze artwork. Please try again.')
  } finally {
    setLoading(false)
  }
}

  return (
    <div className="max-w-4xl mx-auto">
      <div className="glass-effect rounded-2xl p-8">
        <div className="text-center mb-8">
          <h1 className="text-3xl font-bold mb-2">Analyze Artwork</h1>
          <p className="text-gray-300">
            Upload a high-resolution image for brushstroke analysis and authenticity verification
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-8">
          {/* File Upload Section */}
          <div className="space-y-4">
            <label className="block text-lg font-medium">Artwork Image</label>
            
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {/* Upload Area */}
              <div 
                className={`border-2 border-dashed rounded-2xl p-8 text-center transition-all ${
                  file ? 'border-green-500 bg-green-500/10' : 'border-gray-600 hover:border-blue-500 hover:bg-gray-800/50'
                }`}
                onClick={() => document.getElementById('file-input').click()}
              >
                <input
                  id="file-input"
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
                
                {preview ? (
                  <div className="relative">
                    <img 
                      src={preview} 
                      alt="Preview" 
                      className="w-full h-64 object-contain rounded-lg"
                    />
                    <div className="absolute top-2 right-2 bg-green-500/90 text-white p-2 rounded-full">
                      <Check size={20} />
                    </div>
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="w-20 h-20 mx-auto bg-gradient-to-br from-blue-500/20 to-purple-500/20 rounded-2xl flex items-center justify-center">
                      <Upload size={32} className="text-blue-400" />
                    </div>
                    <div>
                      <p className="font-medium">Click to upload artwork image</p>
                      <p className="text-sm text-gray-400 mt-2">
                        Supports JPG, PNG, TIFF, BMP • Max 16MB
                      </p>
                    </div>
                  </div>
                )}
                
                {file && (
                  <p className="mt-4 text-sm text-green-400">
                    ✓ {file.name} ({(file.size / 1024 / 1024).toFixed(2)} MB)
                  </p>
                )}
              </div>

              {/* Metadata Form */}
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium mb-2">Artist</label>
                  <input
                    type="text"
                    name="artist"
                    value={metadata.artist}
                    onChange={handleMetadataChange}
                    placeholder="e.g., Vincent van Gogh"
                    className="w-full px-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium mb-2">Artwork Title</label>
                  <input
                    type="text"
                    name="title"
                    value={metadata.title}
                    onChange={handleMetadataChange}
                    placeholder="e.g., The Starry Night"
                    className="w-full px-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-sm font-medium mb-2">Year Created</label>
                    <input
                      type="text"
                      name="year"
                      value={metadata.year}
                      onChange={handleMetadataChange}
                      placeholder="e.g., 1889"
                      className="w-full px-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
                    />
                  </div>

                  <div>
                    <label className="block text-sm font-medium mb-2">Medium</label>
                    <select
                      name="medium"
                      value={metadata.medium}
                      onChange={handleMetadataChange}
                      className="w-full px-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
                    >
                      <option value="Oil on Canvas">Oil on Canvas</option>
                      <option value="Acrylic">Acrylic</option>
                      <option value="Watercolor">Watercolor</option>
                      <option value="Tempera">Tempera</option>
                      <option value="Charcoal">Charcoal</option>
                      <option value="Mixed Media">Mixed Media</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label className="block text-sm font-medium mb-2">Your Name (Optional)</label>
                  <input
                    type="text"
                    name="uploaded_by"
                    value={metadata.uploaded_by}
                    onChange={handleMetadataChange}
                    placeholder="For attribution"
                    className="w-full px-4 py-3 bg-gray-800/50 border border-gray-700 rounded-xl focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Error Message */}
          {error && (
            <div className="p-4 bg-red-500/10 border border-red-500/30 rounded-xl flex items-start space-x-3">
              <AlertCircle className="text-red-400 mt-0.5" size={20} />
              <p className="text-red-400">{error}</p>
            </div>
          )}

          {/* Analysis Requirements */}
          <div className="bg-gradient-to-r from-blue-500/10 to-purple-500/10 border border-blue-500/20 rounded-xl p-4">
            <h3 className="font-medium mb-2 flex items-center">
              <ImageIcon size={18} className="mr-2 text-blue-400" />
              For Best Results:
            </h3>
            <ul className="text-sm text-gray-300 space-y-1">
              <li>• Use high-resolution images (minimum 2000px on the longest side)</li>
              <li>• Ensure good lighting and minimal glare</li>
              <li>• Capture brushstrokes clearly with minimal compression artifacts</li>
              <li>• Include the entire artwork in frame</li>
            </ul>
          </div>

          {/* Submit Button */}
          <div className="flex justify-center">
            <button
              type="submit"
              disabled={loading || !file}
              className={`px-8 py-4 rounded-xl font-bold text-lg transition-all ${
                loading || !file
                  ? 'bg-gray-700 cursor-not-allowed'
                  : 'bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 hover:scale-105'
              }`}
            >
              {loading ? (
                <div className="flex items-center space-x-3">
                  <div className="loading-spinner-small w-6 h-6"></div>
                  <span>Analyzing Brushstrokes...</span>
                </div>
              ) : (
                <div className="flex items-center space-x-3">
                  <Upload size={20} />
                  <span>Start AI Analysis</span>
                </div>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* How It Works */}
      <div className="mt-12 glass-effect rounded-2xl p-8">
        <h2 className="text-2xl font-bold mb-6 text-center">How AI Brushstroke Analysis Works</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {[
            {
              step: '1',
              title: 'Feature Extraction',
              desc: 'AI extracts 12+ brushstroke characteristics including length, width, texture, and impasto levels'
            },
            {
              step: '2',
              title: 'Pattern Recognition',
              desc: 'Machine learning models compare patterns against database of authentic and fake artworks'
            },
            {
              step: '3',
              title: 'Authenticity Scoring',
              desc: 'Algorithm calculates authenticity probability with confidence metrics and anomaly detection'
            }
          ].map((item, idx) => (
            <div key={idx} className="text-center p-6">
              <div className="w-16 h-16 mx-auto mb-4 bg-gradient-to-br from-blue-500 to-purple-600 rounded-2xl flex items-center justify-center text-2xl font-bold">
                {item.step}
              </div>
              <h3 className="text-xl font-bold mb-3">{item.title}</h3>
              <p className="text-gray-400">{item.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export default UploadForm