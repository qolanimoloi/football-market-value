import nbformat 
from nbconvert import HTMLExporter 
import plotly.io as pio 
pio.renderers.default = "png" 
nb = nbformat.read("Football Player Market Value Analysis.ipynb", as_version=4) 
html_exporter = HTMLExporter() 
body, resources = html_exporter.from_notebook_node(nb) 
f = open("Football Player Market Value Analysis.html", "w", encoding="utf-8") 
f.write(body) 
f.close() 
print("Success!") 
