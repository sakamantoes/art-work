import React, { useState, useEffect } from 'react'
import axios from 'axios'
import { 
  TrendingUp, AlertTriangle, CheckCircle, Clock, 
  Users, BarChart, Shield, Zap 
} from 'lucide-react'
import { Line } from 'react-chartjs-2'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
} from 'chart.js'

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
)

function Dashboard() {
  const [stats, setStats] = useState(null)
  const [recentAnalyses, setRecentAnalyses] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchDashboardData()
  }, [])

  const fetchDashboardData = async () => {
    try {
      const [statsRes, historyRes] = await Promise.all([
        axios.get('/api/stats'),
        axios.get('/api/history?limit=5')
      ])
      
      setStats(statsRes.data)
      setRecentAnalyses(historyRes.data.analyses)
    } catch (error) {
      console.error('Error fetching dashboard data:', error)
    } finally {
      setLoading(false)
    }
  }

  const chartData = {
    labels: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul'],
    datasets: [
      {
        label: 'Authentic Artworks',
        data: [65, 78, 66, 84, 75, 82, 88],
        borderColor: '#10b981',
        backgroundColor: 'rgba(16, 185, 129, 0.1)',
        fill: true,
        tension: 0.4
      },
      {
        label: 'Detected Fakes',
        data: [12, 15, 8, 20, 14, 18, 10],
        borderColor: '#ef4444',
        backgroundColor: 'rgba(239, 68, 68, 0.1)',
        fill: true,
        tension: 0.4
      }
    ]
  }

  const chartOptions = {
    responsive: true,
    plugins: {
      legend: {
        position: 'top',
        labels: {
          color: '#fff'
        }
      }
    },
    scales: {
      x: {
        grid: {
          color: 'rgba(255, 255, 255, 0.1)'
        },
        ticks: {
          color: '#fff'
        }
      },
      y: {
        grid: {
          color: 'rgba(255, 255, 255, 0.1)'
        },
        ticks: {
          color: '#fff'
        }
      }
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="loading-spinner"></div>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {/* Welcome Section */}
      <div className="glass-effect rounded-2xl p-8">
        <div className="flex flex-col md:flex-row items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold mb-2">
              Welcome to ArtAuth AI Dashboard
            </h1>
            <p className="text-gray-300">
              Advanced fake art detection using brushstroke analysis and machine learning
            </p>
          </div>
          <div className="mt-4 md:mt-0 flex items-center space-x-2 p-3 bg-gradient-to-r from-blue-500/20 to-purple-500/20 rounded-xl">
            <Zap className="text-yellow-400" />
            <span className="font-medium">AI Model Accuracy: 94.7%</span>
          </div>
        </div>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <div className="glass-effect rounded-xl p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm">Total Analyses</p>
              <p className="text-3xl font-bold mt-2">
                {stats?.total_analyses || 0}
              </p>
            </div>
            <div className="p-3 bg-blue-500/20 rounded-lg">
              <BarChart className="text-blue-400" size={24} />
            </div>
          </div>
          <div className="mt-4 flex items-center text-sm text-green-400">
            <TrendingUp size={16} />
            <span className="ml-1">+12% this month</span>
          </div>
        </div>

        <div className="glass-effect rounded-xl p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm">Authentic Detected</p>
              <p className="text-3xl font-bold mt-2 text-green-400">
                {stats?.authentic_count || 0}
              </p>
            </div>
            <div className="p-3 bg-green-500/20 rounded-lg">
              <CheckCircle className="text-green-400" size={24} />
            </div>
          </div>
          <p className="mt-2 text-sm text-gray-400">
            {stats?.authentic_percentage?.toFixed(1) || 0}% of total
          </p>
        </div>

        <div className="glass-effect rounded-xl p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm">Fakes Detected</p>
              <p className="text-3xl font-bold mt-2 text-red-400">
                {stats?.fake_count || 0}
              </p>
            </div>
            <div className="p-3 bg-red-500/20 rounded-lg">
              <AlertTriangle className="text-red-400" size={24} />
            </div>
          </div>
          <p className="mt-2 text-sm text-gray-400">
            Prevented potential losses
          </p>
        </div>

        <div className="glass-effect rounded-xl p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-gray-400 text-sm">Avg Confidence</p>
              <p className="text-3xl font-bold mt-2 text-yellow-400">
                {stats?.average_confidence ? (stats.average_confidence * 100).toFixed(1) : 0}%
              </p>
            </div>
            <div className="p-3 bg-yellow-500/20 rounded-lg">
              <Shield className="text-yellow-400" size={24} />
            </div>
          </div>
          <p className="mt-2 text-sm text-gray-400">
            High reliability score
          </p>
        </div>
      </div>

      {/* Chart & Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div className="glass-effect rounded-2xl p-6">
          <h2 className="text-xl font-bold mb-6">Detection Trends</h2>
          <div className="h-64">
            <Line data={chartData} options={chartOptions} />
          </div>
        </div>

        <div className="glass-effect rounded-2xl p-6">
          <div className="flex items-center justify-between mb-6">
            <h2 className="text-xl font-bold">Recent Analyses</h2>
            <Clock size={20} className="text-gray-400" />
          </div>
          
          <div className="space-y-4">
            {recentAnalyses.map((analysis) => (
              <div 
                key={analysis.id} 
                className={`p-4 rounded-lg border ${
                  analysis.prediction.is_authentic 
                    ? 'border-green-500/30 bg-green-500/10' 
                    : 'border-red-500/30 bg-red-500/10'
                }`}
              >
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="font-medium">{analysis.metadata.title}</h3>
                    <p className="text-sm text-gray-400">
                      {analysis.metadata.artist} • {new Date(analysis.timestamp).toLocaleDateString()}
                    </p>
                  </div>
                  <div className={`px-3 py-1 rounded-full text-sm font-medium ${
                    analysis.prediction.is_authentic 
                      ? 'bg-green-500/20 text-green-400' 
                      : 'bg-red-500/20 text-red-400'
                  }`}>
                    {analysis.prediction.is_authentic ? 'AUTHENTIC' : 'FAKE'}
                  </div>
                </div>
                <div className="mt-3 flex items-center justify-between text-sm">
                  <span>Score: {(analysis.prediction.authenticity_score * 100).toFixed(1)}%</span>
                  <span>Confidence: {(analysis.prediction.confidence * 100).toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Features Overview */}
      <div className="glass-effect rounded-2xl p-8">
        <h2 className="text-2xl font-bold mb-6">Brushstroke Analysis Features</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {[
            { title: 'Stroke Morphology', desc: 'Length, width, and curvature analysis', color: 'blue' },
            { title: 'Texture Patterns', desc: 'Energy, entropy, and contrast measurement', color: 'purple' },
            { title: 'Direction Consistency', desc: 'Brushstroke flow and consistency', color: 'green' },
            { title: 'Impasto Detection', desc: 'Paint thickness and relief analysis', color: 'yellow' },
            { title: 'Edge Analysis', desc: 'Stroke edge sharpness and definition', color: 'red' },
            { title: 'Color Variation', desc: 'Pigment distribution and variation', color: 'pink' },
          ].map((feature, idx) => (
            <div key={idx} className="p-4 rounded-xl bg-gradient-to-br from-gray-800/50 to-gray-900/50">
              <div className={`w-12 h-12 rounded-lg bg-${feature.color}-500/20 flex items-center justify-center mb-4`}>
                <div className={`w-6 h-6 bg-${feature.color}-400 rounded`}></div>
              </div>
              <h3 className="font-bold text-lg mb-2">{feature.title}</h3>
              <p className="text-gray-400">{feature.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export default Dashboard