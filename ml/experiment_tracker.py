import os
import json
import pandas as pd
from datetime import datetime
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ExperimentTracker:
    def __init__(self, base_dir: str = 'models'):
        self.base_dir = Path(base_dir)
        self.experiments_dir = self.base_dir / 'experiments'
        self.visualizations_dir = self.base_dir / 'visualizations'
        self.reports_dir = self.base_dir / 'reports'
        
        # Create necessary directories
        for directory in [self.experiments_dir, self.visualizations_dir, self.reports_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize experiment history
        self.experiment_history = self._load_experiment_history()
    
    def _load_experiment_history(self) -> List[Dict[str, Any]]:
        """
        Load all previous experiments
        """
        history = []
        for exp_file in self.experiments_dir.glob('experiment_*.json'):
            try:
                with open(exp_file, 'r') as f:
                    experiment = json.load(f)
                    experiment['file_path'] = str(exp_file)
                    history.append(experiment)
            except Exception as e:
                logger.error(f"Error loading experiment file {exp_file}: {str(e)}")
        
        return sorted(history, key=lambda x: x['timestamp'])
    
    def log_experiment(self, experiment_data: Dict[str, Any]) -> str:
        """
        Log a new experiment
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_file = self.experiments_dir / f'experiment_{timestamp}.json'
        
        # Add timestamp if not present
        if 'timestamp' not in experiment_data:
            experiment_data['timestamp'] = datetime.now().isoformat()
        
        # Save experiment data
        with open(experiment_file, 'w') as f:
            json.dump(experiment_data, f, indent=2)
        
        # Update history
        experiment_data['file_path'] = str(experiment_file)
        self.experiment_history.append(experiment_data)
        
        logger.info(f"Experiment logged to: {experiment_file}")
        return str(experiment_file)
    
    def generate_experiment_summary(self) -> Dict[str, Any]:
        """
        Generate a summary of all experiments
        """
        if not self.experiment_history:
            return {"message": "No experiments found"}
        
        summary = {
            'total_experiments': len(self.experiment_history),
            'best_model': None,
            'metric_trends': {},
            'feature_importance_summary': {},
            'hyperparameter_analysis': {}
        }
        
        # Find best model based on R2 score
        best_exp = max(self.experiment_history, 
                      key=lambda x: x['test_metrics']['r2_score'])
        summary['best_model'] = {
            'timestamp': best_exp['timestamp'],
            'metrics': best_exp['test_metrics'],
            'hyperparameters': best_exp['hyperparameters'],
            'file_path': best_exp['file_path']
        }
        
        # Calculate metric trends
        metrics = ['r2_score', 'rmse', 'mae']
        for metric in metrics:
            values = [exp['test_metrics'][metric] for exp in self.experiment_history]
            summary['metric_trends'][metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        
        # Aggregate feature importance
        feature_importance = {}
        for exp in self.experiment_history:
            for feature, importance in exp['feature_importance'].items():
                if feature not in feature_importance:
                    feature_importance[feature] = []
                feature_importance[feature].append(importance)
        
        summary['feature_importance_summary'] = {
            feature: {
                'mean': np.mean(values),
                'std': np.std(values)
            }
            for feature, values in feature_importance.items()
        }
        
        return summary
    
    def plot_metric_trends(self, metric_name: str = 'r2_score') -> str:
        """
        Plot trends for a specific metric across experiments
        """
        values = [exp['test_metrics'][metric_name] for exp in self.experiment_history]
        timestamps = [exp['timestamp'] for exp in self.experiment_history]
        
        plt.figure(figsize=(12, 6))
        plt.plot(range(len(values)), values, marker='o')
        plt.title(f'{metric_name} Trend Across Experiments')
        plt.xlabel('Experiment Number')
        plt.ylabel(metric_name)
        plt.grid(True)
        
        # Save plot
        plot_path = self.visualizations_dir / f'{metric_name}_trend.png'
        plt.savefig(plot_path)
        plt.close()
        
        return str(plot_path)
    
    def plot_feature_importance(self, top_n: int = 10) -> str:
        """
        Plot average feature importance across experiments
        """
        if not self.experiment_history:
            raise ValueError("No experiments found")
        
        # Calculate average feature importance
        feature_importance = {}
        for exp in self.experiment_history:
            for feature, importance in exp['feature_importance'].items():
                if feature not in feature_importance:
                    feature_importance[feature] = []
                feature_importance[feature].append(importance)
        
        avg_importance = {
            feature: np.mean(values)
            for feature, values in feature_importance.items()
        }
        
        # Sort and get top N features
        top_features = dict(sorted(avg_importance.items(), 
                                 key=lambda x: x[1], 
                                 reverse=True)[:top_n])
        
        # Create plot
        plt.figure(figsize=(12, 6))
        plt.bar(top_features.keys(), top_features.values())
        plt.title(f'Top {top_n} Feature Importance')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save plot
        plot_path = self.visualizations_dir / 'feature_importance.png'
        plt.savefig(plot_path)
        plt.close()
        
        return str(plot_path)
    
    def generate_experiment_report(self) -> str:
        """
        Generate a comprehensive experiment report
        """
        summary = self.generate_experiment_summary()
        
        # Create report content
        report = [
            "# Crop Yield Prediction Model - Experiment Report",
            f"\nReport generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"\n## Overview",
            f"Total experiments: {summary['total_experiments']}",
            "\n## Best Model Performance",
            f"Timestamp: {summary['best_model']['timestamp']}",
            "Metrics:",
            json.dumps(summary['best_model']['metrics'], indent=2),
            "\nHyperparameters:",
            json.dumps(summary['best_model']['hyperparameters'], indent=2),
            "\n## Metric Trends",
        ]
        
        for metric, stats in summary['metric_trends'].items():
            report.extend([
                f"\n### {metric}",
                f"- Mean: {stats['mean']:.4f}",
                f"- Std: {stats['std']:.4f}",
                f"- Min: {stats['min']:.4f}",
                f"- Max: {stats['max']:.4f}"
            ])
        
        # Generate and include plots
        try:
            metric_plot = self.plot_metric_trends('r2_score')
            report.append(f"\n![R2 Score Trend]({metric_plot})")
        except Exception as e:
            logger.error(f"Error generating metric trend plot: {str(e)}")
        
        try:
            importance_plot = self.plot_feature_importance()
            report.append(f"\n![Feature Importance]({importance_plot})")
        except Exception as e:
            logger.error(f"Error generating feature importance plot: {str(e)}")
        
        # Save report
        report_path = self.reports_dir / f'experiment_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.md'
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        logger.info(f"Report generated: {report_path}")
        return str(report_path)
    
    def compare_experiments(self, exp_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Compare specific experiments or latest N experiments
        """
        if not self.experiment_history:
            return {"message": "No experiments to compare"}
        
        if exp_ids:
            experiments = [exp for exp in self.experiment_history 
                         if os.path.basename(exp['file_path']).replace('experiment_', '').replace('.json', '') in exp_ids]
        else:
            # Compare latest 5 experiments by default
            experiments = self.experiment_history[-5:]
        
        comparison = {
            'metrics': {},
            'hyperparameters': {},
            'feature_importance': {}
        }
        
        # Compare metrics
        for exp in experiments:
            exp_id = os.path.basename(exp['file_path']).replace('experiment_', '').replace('.json', '')
            comparison['metrics'][exp_id] = exp['test_metrics']
            comparison['hyperparameters'][exp_id] = exp['hyperparameters']
        
        return comparison