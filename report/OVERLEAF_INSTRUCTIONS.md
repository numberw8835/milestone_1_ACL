# Overleaf Upload Instructions

## Files to Upload

Upload the following files to your Overleaf project:

### 1. Main Document
- `report.tex` (the main LaTeX file)

### 2. Figures (create a `figures/` folder in Overleaf)
Upload all files from the `figures/` directory:
- `avg_points_by_position.png`
- `top5_form_evolution.png`
- `error_distribution.png`
- `actual_vs_predicted.png`
- `feature_importance.png`

## How to Upload to Overleaf

### Method 1: Direct Upload
1. Go to your Overleaf project
2. Click "Upload" button (usually at the top left)
3. Upload `report.tex` to the root directory
4. Create a new folder called `figures`
5. Upload all PNG files to the `figures/` folder
6. Compile the document (should compile automatically)

### Method 2: ZIP Upload
1. Zip the `report.tex` file and the `figures/` folder together
2. Go to Overleaf → New Project → Upload Project
3. Upload the ZIP file
4. Overleaf will extract and set it up automatically

## Compilation Settings

The document uses standard LaTeX packages. Make sure your Overleaf compiler is set to:
- **Compiler:** pdfLaTeX (default)
- **TeX Live version:** 2024 or later (recommended)

## Packages Used

The document uses these LaTeX packages (all standard in Overleaf):
- `geometry` - Page layout
- `booktabs` - Professional tables
- `graphicx` - Images
- `hyperref` - Clickable links
- `xcolor` - Colors
- `tcolorbox` - Colored boxes
- `titlesec` - Section styling
- `fancyhdr` - Headers/footers
- `caption` - Caption styling
- `float` - Figure placement

All packages are included in standard Overleaf installations.

## Custom Colors

The document uses GUC-themed colors:
- **GUC Blue:** RGB(0, 51, 102)
- **GUC Gold:** RGB(218, 165, 32)

## Troubleshooting

### If figures don't show:
- Make sure all PNG files are in a folder called `figures/`
- Check that the folder name matches exactly (lowercase `figures`)
- Verify file names match those in the LaTeX code

### If compilation fails:
- Check that all packages are available (they should be by default)
- Try switching to XeLaTeX if font issues occur (Menu → Compiler → XeLaTeX)
- Look at the log file for specific error messages

### If colors look wrong:
- Colors are defined with RGB values and should render correctly
- If issues persist, you can adjust the color definitions in the preamble

## Structure

The report includes:
1. **Title Page** - With GUC branding and colored boxes
2. **Abstract** - Summary of the project
3. **Table of Contents** - Auto-generated
4. **Sections:**
   - Introduction
   - Data Cleaning
   - EDA (with 2 figures)
   - Feature Engineering
   - Model Performance (with 3 figures)
   - Inference Pipeline
   - Explainable AI
   - Conclusion

## Customization

To customize the document:
- **Colors:** Edit the `\definecolor` commands in the preamble
- **Fonts:** Currently uses Latin Modern (lmodern package)
- **Title Page:** Edit the title page section around line 100
- **Headers/Footers:** Edit the `\fancyhead` and `\fancyfoot` commands

## Contact

If you encounter issues, check:
1. File paths are correct (especially for figures)
2. All files are uploaded to the correct folders
3. The compiler setting is correct

Happy writing! 📝
