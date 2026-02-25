import React, { useState, useEffect, useRef } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { Play, Pause, RotateCcw, Brain, Activity, Download, Upload, Zap, TrendingUp, AlertTriangle, Settings } from 'lucide-react';
import * as tf from '@tensorflow/tfjs';

const MiningRLSimulator = () => {
  const [isRunning, setIsRunning] = useState(false);
  const [time, setTime] = useState(0);
  const [data, setData] = useState([]);
  const [aiMode, setAiMode] = useState('rl');
  const [isTraining, setIsTraining] = useState(false);
  const [episodeReward, setEpisodeReward] = useState(0);
  const [showSettings, setShowSettings] = useState(false);
  const [showComparison, setShowComparison] = useState(false);
  
  const [trainingStats, setTrainingStats] = useState({
    episodes: 0,
    avgReward: 0,
    epsilon: 1.0,
    loss: 0,
    bestReward: -Infinity
  });

  // Predictive maintenance state
  const [maintenance, setMaintenance] = useState({
    wearLevel: 0,
    predictedFailure: 100,
    alerts: []
  });

  // Multi-pool support
  const [currentPool, setCurrentPool] = useState('pool1');
  const [pools] = useState({
    pool1: { name: 'PoolA', fee: 1.0, latency: 50 },
    pool2: { name: 'PoolB', fee: 1.5, latency: 30 },
    pool3: { name: 'PoolC', fee: 0.5, latency: 80 }
  });

  // Dynamic pricing (time-of-use electricity)
  const [dynamicPricing, setDynamicPricing] = useState(true);
  
  const modelRef = useRef(null);
  const targetModelRef = useRef(null);
  const replayBufferRef = useRef([]);
  const episodeStepRef = useRef(0);
  const totalRewardRef = useRef(0);
  const comparisonDataRef = useRef({ rl: [], rule: [], random: [] });
  const trainingLockRef = useRef(false); // Prevent overlapping model.fit calls

  
  const [params, setParams] = useState({
    frequency: 50,
    voltage: 50,
    fanSpeed: 50,
    temperature: 65,
    hashrate: 0,
    power: 0,
    efficiency: 0,
    revenue: 0,
    cost: 0,
    profit: 0
  });

  const [config, setConfig] = useState({
    electricityCost: 0.12,
    btcPrice: 43000,
    blockReward: 6.25,
    networkHashrate: 400,
    maxHashrate: 100,
    maxPower: 3250,
    ambientTemp: 25,
    hardwareModel: 'AntminerS19',
    enablePredictiveMaintenance: true,
    enablePoolSwitching: true
  });

  const RL_CONFIG = {
    stateSize: 10, // Extended state space
    actionSize: 3,
    learningRate: 0.001,
    gamma: 0.95,
    epsilon: 1.0,
    epsilonDecay: 0.995,
    epsilonMin: 0.1,
    batchSize: 32,
    replayBufferSize: 2000,
    targetUpdateFreq: 100
  };

  // Hardware models with different characteristics
  const hardwareModels = {
    'AntminerS19': { maxHash: 100, maxPower: 3250, efficiency: 32.5 },
    'WhatsMinerM30S': { maxHash: 86, maxPower: 3344, efficiency: 38.9 },
    'AvalonMiner1246': { maxHash: 90, maxPower: 3420, efficiency: 38.0 }
  };

  const initializeModel = () => {
    const model = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [RL_CONFIG.stateSize], units: 256, activation: 'relu' }),
        tf.layers.batchNormalization(),
        tf.layers.dropout({ rate: 0.3 }),
        tf.layers.dense({ units: 256, activation: 'relu' }),
        tf.layers.batchNormalization(),
        tf.layers.dropout({ rate: 0.3 }),
        tf.layers.dense({ units: 128, activation: 'relu' }),
        tf.layers.dense({ units: 64, activation: 'relu' }),
        tf.layers.dense({ units: RL_CONFIG.actionSize * 3, activation: 'linear' })
      ]
    });

    model.compile({
      optimizer: tf.train.adam(RL_CONFIG.learningRate),
      loss: 'meanSquaredError',
      metrics: ['mae']
    });

    return model;
  };

  useEffect(() => {
    modelRef.current = initializeModel();
    targetModelRef.current = initializeModel();
    return () => {
      if (modelRef.current) modelRef.current.dispose();
      if (targetModelRef.current) targetModelRef.current.dispose();
    };
  }, []);

  // Dynamic electricity pricing based on time of day
  const getElectricityCost = (timeStep) => {
    if (!dynamicPricing) return config.electricityCost;
    
    const hour = timeStep % 24;
    // Peak hours (6-9 AM, 5-9 PM): Higher rates
    if ((hour >= 6 && hour <= 9) || (hour >= 17 && hour <= 21)) {
      return config.electricityCost * 1.5;
    }
    // Off-peak hours (11 PM - 6 AM): Lower rates
    if (hour >= 23 || hour <= 6) {
      return config.electricityCost * 0.7;
    }
    return config.electricityCost;
  };

  // Predictive maintenance calculation
  const updateMaintenance = (currentParams, timeStep) => {
    // Wear increases with temperature and power usage
    const tempFactor = Math.max(0, (currentParams.temperature - 60) / 30);
    const powerFactor = currentParams.power / config.maxPower;
    const wearIncrease = (tempFactor * 0.5 + powerFactor * 0.3) * 0.1;
    
    const newWearLevel = Math.min(100, maintenance.wearLevel + wearIncrease);
    const predictedFailure = Math.max(0, 100 - newWearLevel * 1.2);
    
    const alerts = [];
    if (predictedFailure < 30) {
      alerts.push({ type: 'critical', msg: 'Maintenance required soon!' });
    } else if (predictedFailure < 50) {
      alerts.push({ type: 'warning', msg: 'Schedule maintenance' });
    }
    
    if (currentParams.temperature > 80) {
      alerts.push({ type: 'critical', msg: 'High temperature detected!' });
    }
    
    return { wearLevel: newWearLevel, predictedFailure, alerts };
  };

  // Auto pool switching based on profitability
  const selectBestPool = () => {
    if (!config.enablePoolSwitching) return currentPool;
    
    let bestPool = currentPool;
    let bestValue = 0;
    
    Object.entries(pools).forEach(([poolId, pool]) => {
      const effectiveFee = 1 - (pool.fee / 100);
      const latencyPenalty = 1 - (pool.latency / 200);
      const value = effectiveFee * latencyPenalty;
      
      if (value > bestValue) {
        bestValue = value;
        bestPool = poolId;
      }
    });
    
    return bestPool;
  };

  const getState = (currentParams) => {
    const timeOfDay = (time % 24) / 24;
    const currentCost = getElectricityCost(time);
    const poolData = pools[currentPool];
    
    return [
      currentParams.frequency / 100,
      currentParams.voltage / 100,
      currentParams.fanSpeed / 100,
      currentParams.temperature / 100,
      currentParams.power / 4000,
      (parseFloat(currentParams.profit) + 1) / 2,
      timeOfDay,
      currentCost / 0.2, // Normalized electricity cost
      maintenance.wearLevel / 100,
      poolData.latency / 100
    ];
  };

  const ruleBasedOptimization = (currentParams, learningFactor) => {
    let targetFreq = currentParams.frequency;
    let targetVolt = currentParams.voltage;
    let targetFan = currentParams.fanSpeed;

    // Temperature management
    if (currentParams.temperature > 75) {
      targetFreq = Math.max(30, targetFreq - 5);
      targetFan = Math.min(100, targetFan + 10);
    } else if (currentParams.temperature < 65) {
      targetFreq = Math.min(85, targetFreq + 2 * learningFactor);
      targetFan = Math.max(40, targetFan - 5);
    }

    // Time-of-use optimization
    const currentCost = getElectricityCost(time);
    if (currentCost > config.electricityCost * 1.2) {
      // Expensive period - reduce usage
      targetFreq = Math.max(40, targetFreq - 10);
    } else if (currentCost < config.electricityCost * 0.8) {
      // Cheap period - increase usage
      targetFreq = Math.min(90, targetFreq + 10);
    }

    const currentProfit = parseFloat(currentParams.profit);
    if (currentProfit < 0) {
      targetFreq = Math.max(30, targetFreq - 3);
      targetVolt = Math.max(40, targetVolt - 3);
    } else {
      targetFreq = Math.min(85, targetFreq + 1 * learningFactor);
      targetVolt = Math.min(80, targetVolt + 1 * learningFactor);
    }

    targetVolt = targetFreq * 0.85 + 15;

    return { frequency: targetFreq, voltage: targetVolt, fanSpeed: targetFan };
  };

  const calculateMetrics = (freq, volt, fan, ambient, cfg) => {
    const hw = hardwareModels[cfg.hardwareModel];
    const hashrate = (freq / 100) * (volt / 100) * hw.maxHash;
    const power = hw.maxPower * (freq / 100) * Math.pow(volt / 100, 2);
    const heatGeneration = power / 10;
    const cooling = (fan / 100) * 4;
    const temp = ambient + heatGeneration - cooling;
    const efficiency = power / hashrate;
    
    const currentCost = getElectricityCost(time);
    const poolData = pools[currentPool];
    const poolFee = poolData.fee / 100;
    
    const secondsPerBlock = 600;
    const hashesPerBlock = cfg.networkHashrate * 1e18 * secondsPerBlock;
    const minerHashesPerSec = hashrate * 1e12;
    const blockProbability = minerHashesPerSec / (hashesPerBlock / secondsPerBlock);
    const btcPerHour = blockProbability * 6 * cfg.blockReward;
    const revenue = btcPerHour * cfg.btcPrice * (1 - poolFee);
    const cost = (power / 1000) * currentCost;
    const profit = revenue - cost;

    return { hashrate, power, temperature: temp, efficiency, revenue, cost, profit };
  };

  const calculateReward = (metrics, newFreq, newVolt, newFan) => {
    const profit = metrics.profit;
    const temp = metrics.temperature;
    const efficiency = metrics.efficiency;
    
    let reward = profit * 10;
    
    // Temperature penalties
    if (temp > 80) reward -= 5;
    if (temp > 85) reward -= 10;
    if (temp > 90) reward -= 20;
    
    // Efficiency bonus
    reward += (40 - efficiency) * 0.1;
    
    // Wear penalty (preventive maintenance)
    if (maintenance.wearLevel > 70) reward -= 2;
    if (maintenance.wearLevel > 85) reward -= 5;
    
    // Extreme settings penalty
    if (newFreq > 90 || newVolt > 90) reward -= 1;
    
    // Time-of-use bonus (mining during cheap electricity)
    const currentCost = getElectricityCost(time);
    if (currentCost < config.electricityCost * 0.8) {
      reward += 1; // Bonus for mining during off-peak
    }
    
    return reward;
  };

  const storeExperience = (state, action, reward, nextState, done) => {
    replayBufferRef.current.push({ state, action, reward, nextState, done });
    if (replayBufferRef.current.length > RL_CONFIG.replayBufferSize) {
      replayBufferRef.current.shift();
    }
  };

  const trainModel = async () => {
  // don't start if not training mode or not enough samples
  if (!isTraining || replayBufferRef.current.length < RL_CONFIG.batchSize) return;

  // prevent concurrent .fit() calls
  if (trainingLockRef.current) return;
  trainingLockRef.current = true;

  try {
    const batch = [];
    for (let i = 0; i < RL_CONFIG.batchSize; i++) {
      const idx = Math.floor(Math.random() * replayBufferRef.current.length);
      batch.push(replayBufferRef.current[idx]);
    }

    const states = batch.map(e => e.state);
    const nextStates = batch.map(e => e.nextState);

    const statesTensor = tf.tensor2d(states);
    const nextStatesTensor = tf.tensor2d(nextStates);

    const currentQs = modelRef.current.predict(statesTensor);
    const nextQs = targetModelRef.current.predict(nextStatesTensor);

    // we need the data as floats to build targets
    const nextQsData = await nextQs.data();
    const currentQsData = await currentQs.data();

    // copy current Qs into targets array
    const targets = Array.from(currentQsData);

    for (let i = 0; i < batch.length; i++) {
      const { reward, done } = batch[i];
      // slice appropriate block for this sample
      const start = i * RL_CONFIG.actionSize * 3;
      const end = start + RL_CONFIG.actionSize * 3;
      const maxNextQ = Math.max(...Array.from(nextQsData).slice(start, end));

      const target = done ? reward : reward + RL_CONFIG.gamma * maxNextQ;
      targets[start] = target; // update first Q of that sample (adjust if your mapping differs)
      // NOTE: this simple update only adjusts the first action-value; if you have a different Q
      // structure you'll want to index correctly per action.
    }

    const targetsTensor = tf.tensor2d(targets, [batch.length, RL_CONFIG.actionSize * 3]);

    // await the fit call (this is the call that must not be concurrent)
    const history = await modelRef.current.fit(statesTensor, targetsTensor, {
      epochs: 1,
      verbose: 0
    });

    const loss = history.history.loss ? history.history.loss[0] : 0;

    // cleanup tensors
    statesTensor.dispose();
    nextStatesTensor.dispose();
    currentQs.dispose();
    nextQs.dispose();
    targetsTensor.dispose();

    // periodic target network update
    if (episodeStepRef.current % RL_CONFIG.targetUpdateFreq === 0) {
      const weights = modelRef.current.getWeights();
      targetModelRef.current.setWeights(weights);
    }

    // decay epsilon and update training stats
    setTrainingStats(prev => {
      const newEps = Math.max(RL_CONFIG.epsilonMin, prev.epsilon * RL_CONFIG.epsilonDecay);
      return {
        ...prev,
        epsilon: newEps,
        loss,
        bestReward: Math.max(prev.bestReward, totalRewardRef.current)
      };
    });

  } catch (err) {
    console.error('trainModel error:', err);
  } finally {
    // release lock so next training can proceed
    trainingLockRef.current = false;
  }
};


  // Export model
  const exportModel = async () => {
    if (!modelRef.current) return;
    await modelRef.current.save('downloads://mining-rl-model');
  };

  // Main simulation loop
  useEffect(() => {
    if (!isRunning || !modelRef.current) return;

    const interval = setInterval(() => {
      const currentTime = time;
      
      setParams(prev => {
        const currentState = getState(prev);
        let newFreq = prev.frequency;
        let newVolt = prev.voltage;
        let newFan = prev.fanSpeed;

        if (aiMode === 'rl') {
          if (Math.random() < trainingStats.epsilon) {
            newFreq = Math.max(30, Math.min(90, prev.frequency + (Math.random() * 20 - 10)));
            newVolt = Math.max(40, Math.min(90, prev.voltage + (Math.random() * 20 - 10)));
            newFan = Math.max(40, Math.min(100, prev.fanSpeed + (Math.random() * 20 - 10)));
          } else {
            const stateTensor = tf.tensor2d([currentState]);
            const prediction = modelRef.current.predict(stateTensor);
            const values = prediction.dataSync();
            stateTensor.dispose();
            prediction.dispose();
            
            newFreq = Math.max(30, Math.min(90, prev.frequency + (values[0] * 10 - 5)));
            newVolt = Math.max(40, Math.min(90, prev.voltage + (values[1] * 10 - 5)));
            newFan = Math.max(40, Math.min(100, prev.fanSpeed + (values[2] * 10 - 5)));
          }
        } else if (aiMode === 'rule') {
          const optimized = ruleBasedOptimization(prev, Math.min(currentTime / 100, 1));
          newFreq = optimized.frequency;
          newVolt = optimized.voltage;
          newFan = optimized.fanSpeed;
        } else {
          newFreq = 50 + Math.random() * 30;
          newVolt = 50 + Math.random() * 30;
          newFan = 50 + Math.random() * 30;
        }

        // Auto pool switching
        if (config.enablePoolSwitching && currentTime % 20 === 0) {
          const bestPool = selectBestPool();
          if (bestPool !== currentPool) {
            setCurrentPool(bestPool);
          }
        }

        const metrics = calculateMetrics(newFreq, newVolt, newFan, config.ambientTemp, config);
        const reward = calculateReward(metrics, newFreq, newVolt, newFan);
        
        // Update maintenance
        if (config.enablePredictiveMaintenance) {
          const maintenanceData = updateMaintenance({ ...prev, ...metrics }, currentTime);
          setMaintenance(maintenanceData);
        }
        
        const updated = {
          frequency: newFreq,
          voltage: newVolt,
          fanSpeed: newFan,
          hashrate: metrics.hashrate || 0,
          power: metrics.power || 0,
          temperature: metrics.temperature || 65,
          efficiency: metrics.efficiency || 0,
          revenue: metrics.revenue || 0,
          cost: metrics.cost || 0,
          profit: metrics.profit || 0
        };

        const nextState = getState(updated);
        const done = episodeStepRef.current >= 200;

        if (aiMode === 'rl' && isTraining) {
          storeExperience(currentState, [newFreq, newVolt, newFan], reward, nextState, done);
          trainModel();
          
          totalRewardRef.current += reward;
          episodeStepRef.current += 1;

          if (done) {
            setTrainingStats(prev => ({
              ...prev,
              episodes: prev.episodes + 1,
              avgReward: (prev.avgReward * prev.episodes + totalRewardRef.current) / (prev.episodes + 1)
            }));
            episodeStepRef.current = 0;
            totalRewardRef.current = 0;
          }
        }

        setEpisodeReward(totalRewardRef.current);

        // Store comparison data
        if (showComparison) {
          comparisonDataRef.current[aiMode].push({
            time: currentTime,
            profit: updated.profit,
            efficiency: updated.efficiency,
            temp: updated.temperature
          });
        }

        setData(d => {
          const currentCost = getElectricityCost(currentTime);
          const newData = [...d, {
            time: currentTime,
            hashrate: updated.hashrate,
            power: updated.power,
            temp: updated.temperature,
            profit: updated.profit,
            efficiency: updated.efficiency,
            reward: reward,
            electricityCost: currentCost,
            wear: maintenance.wearLevel
          }];
          return newData.slice(-100);
        });

        return updated;
      });
      
      setTime(t => t + 1);
    }, 300);

    return () => clearInterval(interval);
  }, [isRunning, time, aiMode, trainingStats.epsilon, isTraining, config, currentPool, maintenance.wearLevel, showComparison]);

  const reset = () => {
    setIsRunning(false);
    setTime(0);
    setData([]);
    episodeStepRef.current = 0;
    totalRewardRef.current = 0;
    setEpisodeReward(0);
    setMaintenance({ wearLevel: 0, predictedFailure: 100, alerts: [] });
    comparisonDataRef.current = { rl: [], rule: [], random: [] };
    setParams({
      frequency: 50,
      voltage: 50,
      fanSpeed: 50,
      temperature: 65,
      hashrate: 0,
      power: 0,
      efficiency: 0,
      revenue: 0,
      cost: 0,
      profit: 0
    });
  };

  const getComparisonStats = () => {
    const stats = {};
    Object.entries(comparisonDataRef.current).forEach(([mode, data]) => {
      if (data.length > 0) {
        stats[mode] = {
          avgProfit: (data.reduce((sum, d) => sum + d.profit, 0) / data.length).toFixed(4),
          avgTemp: (data.reduce((sum, d) => sum + d.temp, 0) / data.length).toFixed(1),
          avgEff: (data.reduce((sum, d) => sum + d.efficiency, 0) / data.length).toFixed(2)
        };
      }
    });
    return stats;
  };

  return (
    <div className="w-full min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 p-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="bg-slate-800 rounded-lg p-6 mb-4 border border-slate-700">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-3">
              <Brain className="text-purple-400" size={32} />
              <div>
                <h1 className="text-3xl font-bold text-white">QVAC mining simulation</h1>
                <p className="text-slate-300">Deep RL with Predictive Maintenance & Dynamic Pricing</p>
              </div>
            </div>
            <button
              onClick={exportModel}
              className="flex items-center gap-2 bg-purple-600 hover:bg-purple-700 text-white px-4 py-2 rounded-lg transition"
            >
              <Download size={20} />
              Export Model
            </button>
          </div>
          
          {/* Controls */}
          <div className="flex flex-wrap gap-3 mt-4">
            <button
              onClick={() => setIsRunning(!isRunning)}
              className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-lg transition"
            >
              {isRunning ? <Pause size={20} /> : <Play size={20} />}
              {isRunning ? 'Pause' : 'Start'}
            </button>
            <button
              onClick={reset}
              className="flex items-center gap-2 bg-slate-600 hover:bg-slate-700 text-white px-4 py-2 rounded-lg transition"
            >
              <RotateCcw size={20} />
              Reset
            </button>
            
            <select
              value={aiMode}
              onChange={(e) => setAiMode(e.target.value)}
              className="bg-slate-700 text-white px-4 py-2 rounded-lg"
            >
              <option value="rl">Deep RL (DQN)</option>
              <option value="rule">Rule-Based</option>
              <option value="random">Random (Baseline)</option>
            </select>

            <label className="flex items-center gap-2 bg-slate-700 px-4 py-2 rounded-lg cursor-pointer">
              <input
                type="checkbox"
                checked={isTraining}
                onChange={(e) => setIsTraining(e.target.checked)}
                disabled={aiMode !== 'rl'}
                className="w-4 h-4"
              />
              <Activity size={20} className="text-green-400" />
              <span className="text-white">Training</span>
            </label>

            <button
              onClick={() => setShowSettings(!showSettings)}
              className="flex items-center gap-2 bg-slate-700 hover:bg-slate-600 text-white px-4 py-2 rounded-lg transition"
            >
              <Settings size={20} />
              Settings
            </button>

            <button
              onClick={() => setShowComparison(!showComparison)}
              className="flex items-center gap-2 bg-slate-700 hover:bg-slate-600 text-white px-4 py-2 rounded-lg transition"
            >
              <TrendingUp size={20} />
              Compare
            </button>
          </div>
        </div>

        {/* Settings Panel */}
        {showSettings && (
          <div className="bg-slate-800 rounded-lg p-6 mb-4 border border-slate-700">
            <h2 className="text-xl font-bold text-white mb-4">Configuration</h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div>
                <label className="text-slate-300 text-sm">Hardware Model</label>
                <select
                  value={config.hardwareModel}
                  onChange={(e) => setConfig({...config, hardwareModel: e.target.value})}
                  className="w-full bg-slate-700 text-white px-3 py-2 rounded mt-1"
                >
                  <option value="AntminerS19">Antminer S19</option>
                  <option value="WhatsMinerM30S">WhatsMiner M30S</option>
                  <option value="AvalonMiner1246">AvalonMiner 1246</option>
                </select>
              </div>
              <div>
                <label className="text-slate-300 text-sm">Base Electricity ($/kWh)</label>
                <input
                  type="number"
                  step="0.01"
                  value={config.electricityCost}
                  onChange={(e) => setConfig({...config, electricityCost: parseFloat(e.target.value)})}
                  className="w-full bg-slate-700 text-white px-3 py-2 rounded mt-1"
                />
              </div>
              <div>
                <label className="text-slate-300 text-sm">BTC Price ($)</label>
                <input
                  type="number"
                  step="1000"
                  value={config.btcPrice}
                  onChange={(e) => setConfig({...config, btcPrice: parseFloat(e.target.value)})}
                  className="w-full bg-slate-700 text-white px-3 py-2 rounded mt-1"
                />
              </div>
              <div>
                <label className="text-slate-300 text-sm">Ambient Temp (°C)</label>
                <input
                  type="number"
                  value={config.ambientTemp}
                  onChange={(e) => setConfig({...config, ambientTemp: parseFloat(e.target.value)})}
                  className="w-full bg-slate-700 text-white px-3 py-2 rounded mt-1"
                />
              </div>
            </div>
            <div className="flex gap-4 mt-4">
              <label className="flex items-center gap-2 text-white">
                <input
                  type="checkbox"
                  checked={dynamicPricing}
                  onChange={(e) => setDynamicPricing(e.target.checked)}
                  className="w-4 h-4"
                />
                <Zap size={16} className="text-yellow-400" />
                Dynamic Electricity Pricing
              </label>
              <label className="flex items-center gap-2 text-white">
                <input
                  type="checkbox"
                  checked={config.enablePredictiveMaintenance}
                  onChange={(e) => setConfig({...config, enablePredictiveMaintenance: e.target.checked})}
                  className="w-4 h-4"
                />
                <AlertTriangle size={16} className="text-orange-400" />
                Predictive Maintenance
              </label>
              <label className="flex items-center gap-2 text-white">
                <input
                  type="checkbox"
                  checked={config.enablePoolSwitching}
                  onChange={(e) => setConfig({...config, enablePoolSwitching: e.target.checked})}
                  className="w-4 h-4"
                />
                <TrendingUp size={16} className="text-blue-400" />
                Auto Pool Switching
              </label>
            </div>
          </div>
        )}

        {/* Alerts & Maintenance */}
        {config.enablePredictiveMaintenance && maintenance.alerts.length > 0 && (
          <div className="bg-slate-800 rounded-lg p-4 mb-4 border-l-4 border-orange-500">
            <div className="flex items-center gap-2 mb-2">
              <AlertTriangle className="text-orange-400" size={24} />
              <h3 className="text-lg font-bold text-white">System Alerts</h3>
            </div>
            {maintenance.alerts.map((alert, idx) => (
              <div key={idx} className={`text-sm ${alert.type === 'critical' ? 'text-red-400' : 'text-yellow-400'}`}>
                • {alert.msg}
              </div>
            ))}
          </div>
        )}

        {/* RL Stats */}
        {aiMode === 'rl' && (
          <div className="bg-slate-800 rounded-lg p-6 mb-4 border border-purple-500">
            <h2 className="text-xl font-bold text-white mb-4">RL Training Stats</h2>
            <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
              <div>
                <div className="text-slate-400 text-sm">Episodes</div>
                <div className="text-2xl font-bold text-purple-400">{trainingStats.episodes}</div>
              </div>
              <div>
                <div className="text-slate-400 text-sm">Avg Reward</div>
                <div className="text-2xl font-bold text-green-400">{trainingStats.avgReward.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-slate-400 text-sm">Best Reward</div>
                <div className="text-2xl font-bold text-cyan-400">
                  {trainingStats.bestReward === -Infinity ? '0.00' : trainingStats.bestReward.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-slate-400 text-sm">Epsilon (ε)</div>
                <div className="text-2xl font-bold text-yellow-400">{trainingStats.epsilon.toFixed(3)}</div>
              </div>
              <div>
                <div className="text-slate-400 text-sm">Episode Reward</div>
                <div className="text-2xl font-bold text-blue-400">{episodeReward.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-slate-400 text-sm">Loss</div>
                <div className="text-2xl font-bold text-red-400">{trainingStats.loss.toFixed(4)}</div>
              </div>
            </div>
          </div>
        )}

        {/* Comparison Stats */}
        {showComparison && Object.keys(getComparisonStats()).length > 0 && (
          <div className="bg-slate-800 rounded-lg p-6 mb-4 border border-blue-500">
            <h2 className="text-xl font-bold text-white mb-4">Performance Comparison</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-white">
                <thead>
                  <tr className="border-b border-slate-700">
                    <th className="text-left p-2">Method</th>
                    <th className="text-left p-2">Avg Profit ($/hr)</th>
                    <th className="text-left p-2">Avg Temperature (°C)</th>
                    <th className="text-left p-2">Avg Efficiency (J/TH)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(getComparisonStats()).map(([mode, stats]) => (
                    <tr key={mode} className="border-b border-slate-700">
                      <td className="p-2 font-semibold capitalize">{mode === 'rl' ? 'Deep RL' : mode}</td>
                      <td className="p-2 text-green-400">${stats.avgProfit}</td>
                      <td className="p-2 text-orange-400">{stats.avgTemp}</td>
                      <td className="p-2 text-blue-400">{stats.avgEff}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Metrics Grid */}
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-4">
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <div className="text-slate-400 text-sm">Hashrate</div>
            <div className="text-2xl font-bold text-green-400">{params.hashrate.toFixed(2)} TH/s</div>
          </div>
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <div className="text-slate-400 text-sm">Power</div>
            <div className="text-2xl font-bold text-yellow-400">{params.power.toFixed(0)} W</div>
          </div>
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <div className="text-slate-400 text-sm">Temperature</div>
            <div className="text-2xl font-bold text-orange-400">{params.temperature.toFixed(1)}°C</div>
          </div>
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <div className="text-slate-400 text-sm">Profit/hr</div>
            <div className={`text-2xl font-bold ${params.profit >= 0 ? 'text-green-400' : 'text-red-400'}`}>
              ${params.profit.toFixed(4)}
            </div>
          </div>
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <div className="text-slate-400 text-sm">Current Pool</div>
            <div className="text-2xl font-bold text-purple-400">{pools[currentPool].name}</div>
            <div className="text-xs text-slate-400">Fee: {pools[currentPool].fee}%</div>
          </div>
        </div>

        {/* Maintenance & Electricity */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
          {config.enablePredictiveMaintenance && (
            <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
              <h3 className="text-lg font-semibold text-white mb-3">Predictive Maintenance</h3>
              <div className="space-y-3">
                <div>
                  <div className="flex justify-between text-slate-300 mb-1">
                    <span>Hardware Wear Level</span>
                    <span>{maintenance.wearLevel.toFixed(1)}%</span>
                  </div>
                  <div className="w-full bg-slate-700 rounded-full h-3">
                    <div
                      className={`h-3 rounded-full transition-all ${
                        maintenance.wearLevel > 70 ? 'bg-red-500' : 
                        maintenance.wearLevel > 50 ? 'bg-yellow-500' : 'bg-green-500'
                      }`}
                      style={{ width: `${maintenance.wearLevel}%` }}
                    />
                  </div>
                </div>
                <div>
                  <div className="flex justify-between text-slate-300 mb-1">
                    <span>Time Until Maintenance</span>
                    <span>{maintenance.predictedFailure.toFixed(0)} hrs</span>
                  </div>
                  <div className="w-full bg-slate-700 rounded-full h-3">
                    <div
                      className={`h-3 rounded-full transition-all ${
                        maintenance.predictedFailure < 30 ? 'bg-red-500' : 
                        maintenance.predictedFailure < 50 ? 'bg-yellow-500' : 'bg-green-500'
                      }`}
                      style={{ width: `${maintenance.predictedFailure}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-3">Electricity Cost</h3>
            <div className="space-y-2">
              <div className="flex justify-between text-slate-300">
                <span>Base Rate:</span>
                <span>${config.electricityCost.toFixed(3)}/kWh</span>
              </div>
              <div className="flex justify-between text-slate-300">
                <span>Current Rate:</span>
                <span className={dynamicPricing ? 'text-yellow-400' : ''}>
                  ${getElectricityCost(time).toFixed(3)}/kWh
                </span>
              </div>
              <div className="flex justify-between text-slate-300">
                <span>Hour of Day:</span>
                <span>{time % 24}:00</span>
              </div>
              {dynamicPricing && (
                <div className="text-xs text-slate-400 mt-2">
                  Peak: 6-9 AM, 5-9 PM (+50%) | Off-Peak: 11 PM-6 AM (-30%)
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Hardware Parameters */}
        <div className="bg-slate-800 rounded-lg p-6 mb-4 border border-slate-700">
          <h2 className="text-xl font-bold text-white mb-4">Hardware Parameters</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div>
              <div className="flex justify-between text-slate-300 mb-2">
                <span>Frequency</span>
                <span>{params.frequency.toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-700 rounded-full h-3">
                <div
                  className="bg-blue-500 h-3 rounded-full transition-all"
                  style={{ width: `${params.frequency}%` }}
                />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-slate-300 mb-2">
                <span>Voltage</span>
                <span>{params.voltage.toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-700 rounded-full h-3">
                <div
                  className="bg-yellow-500 h-3 rounded-full transition-all"
                  style={{ width: `${params.voltage}%` }}
                />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-slate-300 mb-2">
                <span>Fan Speed</span>
                <span>{params.fanSpeed.toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-700 rounded-full h-3">
                <div
                  className="bg-cyan-500 h-3 rounded-full transition-all"
                  style={{ width: `${params.fanSpeed}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Charts */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-2">Performance</h3>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis dataKey="time" stroke="#9ca3af" />
                <YAxis stroke="#9ca3af" />
                <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                <Legend />
                <Line type="monotone" dataKey="hashrate" stroke="#10b981" name="Hashrate (TH/s)" dot={false} />
                <Line type="monotone" dataKey="power" stroke="#f59e0b" name="Power (W)" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-2">Profit & Cost</h3>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis dataKey="time" stroke="#9ca3af" />
                <YAxis stroke="#9ca3af" />
                <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                <Legend />
                <Line type="monotone" dataKey="profit" stroke="#10b981" name="Profit ($/hr)" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-2">Temperature & Wear</h3>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis dataKey="time" stroke="#9ca3af" />
                <YAxis stroke="#9ca3af" />
                <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                <Legend />
                <Line type="monotone" dataKey="temp" stroke="#f97316" name="Temp (°C)" dot={false} />
                {config.enablePredictiveMaintenance && (
                  <Line type="monotone" dataKey="wear" stroke="#ef4444" name="Wear Level (%)" dot={false} />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-2">
              {aiMode === 'rl' ? 'RL Reward' : 'Efficiency'}
            </h3>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                <XAxis dataKey="time" stroke="#9ca3af" />
                <YAxis stroke="#9ca3af" />
                <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                <Legend />
                {aiMode === 'rl' ? (
                  <Line type="monotone" dataKey="reward" stroke="#a855f7" name="Reward" dot={false} />
                ) : (
                  <Line type="monotone" dataKey="efficiency" stroke="#3b82f6" name="Efficiency (J/TH)" dot={false} />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {dynamicPricing && (
            <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
              <h3 className="text-lg font-semibold text-white mb-2">Electricity Pricing</h3>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                  <XAxis dataKey="time" stroke="#9ca3af" />
                  <YAxis stroke="#9ca3af" />
                  <Tooltip contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }} />
                  <Legend />
                  <Line type="monotone" dataKey="electricityCost" stroke="#fbbf24" name="Cost ($/kWh)" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          <div className="bg-slate-800 rounded-lg p-4 border border-slate-700">
            <h3 className="text-lg font-semibold text-white mb-2">Pool Information</h3>
            <div className="space-y-2">
              {Object.entries(pools).map(([poolId, pool]) => (
                <div 
                  key={poolId}
                  className={`p-3 rounded ${poolId === currentPool ? 'bg-purple-900 border border-purple-500' : 'bg-slate-700'}`}
                >
                  <div className="flex justify-between items-center">
                    <span className="text-white font-semibold">{pool.name}</span>
                    {poolId === currentPool && (
                      <span className="text-xs bg-green-500 text-white px-2 py-1 rounded">Active</span>
                    )}
                  </div>
                  <div className="text-sm text-slate-300 mt-1">
                    Fee: {pool.fee}% | Latency: {pool.latency}ms
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Footer Info */}
        <div className="bg-slate-800 rounded-lg p-4 mt-4 border border-slate-700">
          <div className="text-slate-400 text-sm">
            <strong className="text-white">Model:</strong> {config.hardwareModel} | 
            <strong className="text-white ml-2">Max Hashrate:</strong> {hardwareModels[config.hardwareModel].maxHash} TH/s | 
            <strong className="text-white ml-2">Max Power:</strong> {hardwareModels[config.hardwareModel].maxPower} W | 
            <strong className="text-white ml-2">Base Efficiency:</strong> {hardwareModels[config.hardwareModel].efficiency} J/TH
          </div>
        </div>
      </div>
    </div>
  );
};

export default MiningRLSimulator;