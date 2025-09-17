import { useState, useEffect } from "react"
import type { PredictionInput, PredictionOutput } from "./types"
import "./index.css"

const API_BASE_URL = "http://localhost:8000"

function App() {
  return (
    <div className="p-4">
      <h1 className="text-2xl font-bold">It works!</h1>
      <p>The frontend is rendering correctly. The original component will be restored next.</p>
    </div>
  )
}

export default App;

/*


import { useState, useEffect } from "react"
import type { PredictionInput, PredictionOutput } from "./types"
import "./index.css"

const API_BASE_URL = "http://localhost:8000"

function App() {
  const [states, setStates] = useState<string[]>([])
  const [districts, setDistricts] = useState<string[]>([])
  const [crops, setCrops] = useState<string[]>([])
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PredictionOutput | null>(null)
  const [error, setError] = useState<string | null>(null)
  
  const [formData, setFormData] = useState<PredictionInput>({
    state_name: "",
    district_name: "",
    crop: "",
    area: 0,
    production: 0,
    year: new Date().getFullYear()
  })

  useEffect(() => {
    // Fetch initial data
    fetchStates()
    fetchCrops()
  }, [])

  const fetchStates = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/states`)
      if (!response.ok) throw new Error("Failed to fetch states")
      const data = await response.json()
      setStates(data)
    } catch (err) {
      setError("Error fetching states: " + (err instanceof Error ? err.message : String(err)))
    }
  }

  const fetchDistricts = async (state: string) => {
    try {
      const response = await fetch(`${API_BASE_URL}/districts/${state}`)
      if (!response.ok) throw new Error("Failed to fetch districts")
      const data = await response.json()
      setDistricts(data)
    } catch (err) {
      setError("Error fetching districts: " + (err instanceof Error ? err.message : String(err)))
    }
  }

  const fetchCrops = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/crops`)
      if (!response.ok) throw new Error("Failed to fetch crops")
      const data = await response.json()
      setCrops(data)
    } catch (err) {
      setError("Error fetching crops: " + (err instanceof Error ? err.message : String(err)))
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(formData),
      })
      
      if (!response.ok) throw new Error("Prediction request failed")
      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError("Error making prediction: " + (err instanceof Error ? err.message : String(err)))
    } finally {
      setLoading(false)
    }
  }

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: name === "area" || name === "production" || name === "year" ? Number(value) : value
    }))

    if (name === "state_name") {
      fetchDistricts(value)
    }
  }

  return (
    <div className="min-h-screen bg-gray-100 p-6">
      <div className="max-w-4xl mx-auto bg-white rounded-lg shadow-lg p-6">
        <h1 className="text-3xl font-bold text-gray-900 mb-4">Crop Yield Prediction</h1>
        {error && (
          <div className="mb-4 p-4 text-red-700 bg-red-100 rounded-lg">
            {error}
          </div>
        )}
        <form onSubmit={handleSubmit} className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <label className="block text-sm font-medium text-gray-700">State</label>
              <select
                name="state_name"
                value={formData.state_name}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
              >
                <option value="">Select a state</option>
                {states.map(state => (
                  <option key={state} value={state}>{state}</option>
                ))}
              </select>
            </div>
            
            <div>
              <label className="block text-sm font-medium text-gray-700">District</label>
              <select
                name="district_name"
                value={formData.district_name}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
                disabled={!formData.state_name}
              >
                <option value="">Select a district</option>
                {districts.map(district => (
                  <option key={district} value={district}>{district}</option>
                ))}
              </select>
            </div>
            
            <div>
              <label className="block text-sm font-medium text-gray-700">Crop</label>
              <select
                name="crop"
                value={formData.crop}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
              >
                <option value="">Select a crop</option>
                {crops.map(crop => (
                  <option key={crop} value={crop}>{crop}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700">Year</label>
              <input
                type="number"
                name="year"
                value={formData.year}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
                min="1900"
                max="2100"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700">Area (1000 ha)</label>
              <input
                type="number"
                name="area"
                value={formData.area}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
                min="0"
                step="0.01"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-700">Production (1000 tons)</label>
              <input
                type="number"
                name="production"
                value={formData.production}
                onChange={handleInputChange}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm focus:border-indigo-500 focus:ring-indigo-500"
                required
                min="0"
                step="0.01"
              />
            </div>
          </div>

          <div className="mt-6">
            <button
              type="submit"
              disabled={loading}
              className={`w-full bg-blue-500 text-white px-4 py-2 rounded hover:bg-blue-600 disabled:opacity-50 disabled:cursor-not-allowed`}
            >
              {loading ? "Predicting..." : "Predict Yield"}
            </button>
          </div>
        </form>

        {result && (
          <div className="mt-8 p-4 bg-green-50 rounded-lg">
            <h2 className="text-xl font-semibold text-gray-900 mb-2">Prediction Result</h2>
            <p className="text-gray-600">Predicted Yield: {result.predicted_yield.toFixed(2)} tons/ha</p>
            <p className="text-gray-600">
              Confidence Interval: [{result.confidence_interval[0].toFixed(2)}, {result.confidence_interval[1].toFixed(2)}]
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

export default App

*/
