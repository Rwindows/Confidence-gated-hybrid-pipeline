import pandas as pd
import json
from pathlib import Path

def create_dashboard():
    """Create an interactive HTML dashboard for inference results."""
    
    # Load results
    json_path = 'data/inference_results.json'
    csv_path = 'data/inference_results.csv'
    
    if not Path(json_path).exists():
        print(f"❌ Results not found at {json_path}")
        print("Please run: python src/inference.py")
        return
    
    # Load JSON for detailed info
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    results = data['results']
    stats = data['statistics']

    # Compute spectrum distribution from results
    spectrum_counts = {'None': 0, 'Mild': 0, 'Moderate': 0, 'Severe': 0}
    for r in results:
        lvl = r.get('severity_level', 'None') or 'None'
        if lvl in spectrum_counts:
            spectrum_counts[lvl] += 1
        else:
            spectrum_counts['None'] += 1
    
    # Load CSV for easy table display
    df = pd.read_csv(csv_path)
    
    # Create HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Stress Detection Pipeline - Results Dashboard</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        .header {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 30px;
        }}
        
        h1 {{
            color: #667eea;
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .subtitle {{
            color: #666;
            font-size: 1.1em;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .stat-card {{
            background: white;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            text-align: center;
            transition: transform 0.3s ease;
        }}
        
        .stat-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.15);
        }}
        
        .stat-value {{
            font-size: 3em;
            font-weight: bold;
            color: #667eea;
            margin: 10px 0;
        }}
        
        .stat-label {{
            color: #666;
            font-size: 1.1em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .table-container {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            overflow-x: auto;
            margin-bottom: 30px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        
        th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
            position: sticky;
            top: 0;
        }}
        
        td {{
            padding: 12px 15px;
            border-bottom: 1px solid #eee;
        }}
        
        tr:hover {{
            background-color: #f8f9ff;
        }}
        
        .badge {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.85em;
            font-weight: 600;
        }}
        
        .badge-stressed {{
            background-color: #fee;
            color: #c33;
        }}
        
        .badge-not-stressed {{
            background-color: #efe;
            color: #3c3;
        }}
        
        .badge-gpt4 {{
            background-color: #e3f2fd;
            color: #1976d2;
        }}
        
        .badge-clinicalbert {{
            background-color: #f3e5f5;
            color: #7b1fa2;
        }}
        
        .confidence {{
            font-weight: 600;
            color: #667eea;
        }}
        
        .note-id {{
            font-family: monospace;
            font-size: 0.85em;
            color: #666;
        }}
        
        .details-section {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 30px;
        }}
        
        .detail-card {{
            background: #f8f9ff;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }}
        
        .detail-card h3 {{
            color: #667eea;
            margin-bottom: 10px;
        }}
        
        .reasoning {{
            color: #555;
            line-height: 1.6;
            margin: 10px 0;
        }}
        
        .phrases {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 10px;
        }}
        
        .phrase {{
            background: white;
            padding: 8px 15px;
            border-radius: 20px;
            border: 2px solid #667eea;
            color: #667eea;
            font-size: 0.9em;
        }}
        
        .explanation {{
            background: #fff9e6;
            padding: 15px;
            border-radius: 8px;
            margin-top: 10px;
            border-left: 4px solid #ffc107;
        }}
        
        .explanation-phrase {{
            background: white;
            padding: 8px 15px;
            border-radius: 20px;
            margin: 5px;
            display: inline-block;
            border: 2px solid #ffc107;
        }}
        
        .score {{
            color: #666;
            font-size: 0.85em;
            margin-left: 5px;
        }}

        .badge-none {{ background-color: #e8f5e9; color: #2e7d32; }}
        .badge-mild {{ background-color: #fffde7; color: #f9a825; }}
        .badge-moderate {{ background-color: #fff3e0; color: #e65100; }}
        .badge-severe {{ background-color: #fce4ec; color: #b71c1c; }}

        .spectrum-bar-wrap {{
            background: #eee;
            border-radius: 8px;
            height: 10px;
            margin: 6px 0 2px 0;
            width: 100%;
        }}
        .spectrum-bar {{
            height: 10px;
            border-radius: 8px;
            transition: width 0.4s;
        }}
        .severity-section {{
            background: #f0f4ff;
            padding: 12px 15px;
            border-radius: 8px;
            margin-top: 10px;
            border-left: 4px solid #5c6bc0;
        }}
        .summary-text {{
            color: #444;
            font-style: italic;
            margin-top: 6px;
            font-size: 0.95em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 Stress Detection Pipeline Dashboard</h1>
            <p class="subtitle">Confidence-Gated Hybrid AI System with Explainability</p>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Total Predictions</div>
                <div class="stat-value">{stats['total_predictions']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Stressed Cases</div>
                <div class="stat-value">{stats['stressed_count']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Not Stressed</div>
                <div class="stat-value">{stats['not_stressed_count']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Routed to GPT-4</div>
                <div class="stat-value">{stats['routed_to_gpt4']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Stress Rate</div>
                <div class="stat-value">{stats['stress_rate']:.1f}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Coverage</div>
                <div class="stat-value">{stats['coverage']:.1f}%</div>
            </div>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">🟢 None</div>
                <div class="stat-value" style="color:#2e7d32">{spectrum_counts['None']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">🟡 Mild</div>
                <div class="stat-value" style="color:#f9a825">{spectrum_counts['Mild']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">🟠 Moderate</div>
                <div class="stat-value" style="color:#e65100">{spectrum_counts['Moderate']}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">🔴 Severe</div>
                <div class="stat-value" style="color:#b71c1c">{spectrum_counts['Severe']}</div>
            </div>
        </div>
        
        <div class="table-container">
            <h2 style="margin-bottom: 20px; color: #667eea;">📊 Predictions Overview</h2>
            <table>
                <thead>
                    <tr>
                        <th>Note ID</th>
                        <th>Stage-1 Prediction</th>
                        <th>Confidence</th>
                        <th>Routed to GPT-4</th>
                        <th>Final Prediction</th>
                        <th>Severity</th>
                        <th>Final Stage</th>
                    </tr>
                </thead>
                <tbody>
"""
    
    # Build severity lookup from JSON results
    severity_lookup = {r['note_id']: r for r in results}

    # Add table rows
    for _, row in df.iterrows():
        note_id_short = row['note_id'][:40] + '...' if len(str(row['note_id'])) > 40 else row['note_id']
        stage1_badge = 'badge-stressed' if row['stage1_label'] == 'Stressed' else 'badge-not-stressed'
        final_badge = 'badge-stressed' if row['final_label'] == 'Stressed' else 'badge-not-stressed'
        routed = '✅ Yes' if row['routed_to_gpt4'] else '❌ No'
        r = severity_lookup.get(row['note_id'], {})
        sev_lvl = r.get('severity_level', 'None') or 'None'
        sev_badge = {'None': 'badge-none', 'Mild': 'badge-mild', 'Moderate': 'badge-moderate', 'Severe': 'badge-severe'}.get(sev_lvl, 'badge-none')
        sev_icon = {'None': '🟢', 'Mild': '🟡', 'Moderate': '🟠', 'Severe': '🔴'}.get(sev_lvl, '🟢')

        html += f"""
                    <tr>
                        <td class="note-id">{note_id_short}</td>
                        <td><span class="badge {stage1_badge}">{row['stage1_label']}</span></td>
                        <td class="confidence">{row['stage1_confidence']:.4f}</td>
                        <td>{routed}</td>
                        <td><span class="badge {final_badge}">{row['final_label']}</span></td>
                        <td><span class="badge {sev_badge}">{sev_icon} {sev_lvl}</span></td>
                        <td><span class="badge badge-gpt4">{row['final_stage']}</span></td>
                    </tr>
"""
    
    html += """
                </tbody>
            </table>
        </div>
        
        <div class="details-section">
            <h2 style="margin-bottom: 20px; color: #667eea;">🔍 Detailed Results with Explanations</h2>
"""
    
    # Add detailed cards for each result
    for i, result in enumerate(results[:10], 1):  # Show first 10
        note_id_short = result['note_id'][:50] + '...' if len(result['note_id']) > 50 else result['note_id']
        
        html += f"""
            <div class="detail-card">
                <h3>Result #{i}: {note_id_short}</h3>
                <p><strong>Stage-1:</strong> <span class="badge {'badge-stressed' if result['stage1_label'] == 'Stressed' else 'badge-not-stressed'}">{result['stage1_label']}</span> 
                   (Confidence: <span class="confidence">{result['stage1_confidence']:.4f}</span>)</p>
                <p><strong>Final Decision:</strong> <span class="badge {'badge-stressed' if result['final_label'] == 'Stressed' else 'badge-not-stressed'}">{result['final_label']}</span> 
                   (from {result['final_stage']})</p>
"""
        
        # Add severity / spectrum section
        sev_lvl = result.get('severity_level', 'None') or 'None'
        sev_score = result.get('severity_score', 0) or 0
        summary = result.get('summary', '') or ''
        sev_color = {'None': '#2e7d32', 'Mild': '#f9a825', 'Moderate': '#e65100', 'Severe': '#b71c1c'}.get(sev_lvl, '#2e7d32')
        sev_icon = {'None': '🟢', 'Mild': '🟡', 'Moderate': '🟠', 'Severe': '🔴'}.get(sev_lvl, '🟢')
        bar_pct = int(sev_score * 10)
        html += f"""
                <div class="severity-section">
                    <strong>📊 Severity Spectrum:</strong>
                    <span class="badge badge-{'none' if sev_lvl=='None' else sev_lvl.lower()}" style="margin-left:8px">{sev_icon} {sev_lvl} ({sev_score}/10)</span>
                    <div class="spectrum-bar-wrap">
                        <div class="spectrum-bar" style="width:{bar_pct}%; background:{sev_color};"></div>
                    </div>
                    <div class="summary-text">{summary}</div>
                </div>
"""

        # Add GPT-4 reasoning if available
        if result.get('gpt4_reasoning') and result['gpt4_reasoning'] != 'GPT-4 not available':
            html += f"""
                <div class="reasoning">
                    <strong>🤖 GPT-4 Reasoning:</strong><br>
                    {result['gpt4_reasoning']}
                </div>
"""

            if result.get('gpt4_supporting_phrases'):
                html += '<div class="phrases"><strong>Supporting Phrases:</strong> '
                for phrase in result['gpt4_supporting_phrases']:
                    html += f'<span class="phrase">{phrase}</span>'
                html += '</div>'
        
        # Add explanation if available
        if result.get('explanation') and result['explanation']:
            exp = result['explanation']
            html += f"""
                <div class="explanation">
                    <strong>💡 Explainability ({exp['method']}):</strong><br>
                    <small>Top phrases that influenced the prediction:</small><br>
"""
            for phrase_info in exp['top_phrases']:
                html += f'<span class="explanation-phrase">{phrase_info["phrase"]}<span class="score">({phrase_info["attribution_score"]:.4f})</span></span>'
            
            html += f'<br><small style="color: #666;">Convergence Delta: {exp["convergence_delta"]:.6f}</small>'
            html += '</div>'
        
        html += '</div>'
    
    html += """
        </div>
    </div>
</body>
</html>
"""
    
    # Save HTML
    output_path = 'data/dashboard.html'
    with open(output_path, 'w') as f:
        f.write(html)
    
    print(f"✅ Dashboard created: {output_path}")
    print(f"\nOpen in browser:")
    print(f"  file://{Path(output_path).absolute()}")
    
    return output_path


if __name__ == "__main__":
    create_dashboard()
