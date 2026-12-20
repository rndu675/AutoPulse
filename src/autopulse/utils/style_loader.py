# ==============================================================================
# STYLE LOADER UTILITY
# ==============================================================================
from autopulse.paths import CSS_DIR, ICONS_DIR

def load_css(file_name):
    """
    Reads a stylesheet file from the css directory and wraps it in a <style> block.
    """
    css_path = CSS_DIR / file_name
    
    # Read file contents if file exists
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            return f"<style>{f.read()}</style>"
    return ""

def load_svg(file_name):
    """
    Reads an SVG file from the images/icons directory and returns it as a clean single-line string.
    """
    svg_path = ICONS_DIR / file_name
    if svg_path.exists():
        with open(svg_path, "r", encoding="utf-8") as f:
            # Join lines stripping newlines and leading/trailing indentation
            return "".join(line.strip() for line in f)
    return ""

def clean_html(html_str):
    """
    Strips leading and trailing whitespace from each line of the HTML string
    to prevent markdown parsers from treating indented lines as code blocks.
    """
    if not html_str:
        return ""
    return "\n".join(line.strip() for line in html_str.split("\n"))


