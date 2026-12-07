### Pixel
This is a project that aims to build a live pixel rendering software that connects directly to a esp32 rgb matrix panel to display and cycle through custom python animations all directly from hosted software that will enable and allow for live updates and uploads of new animations directly to the panel

Right now, this repo just contains some curated animations I am working on building a custom framework to get full rendering capabilities through the panel

### Artworks
<table>
  <tr>
    <td align="center"><a href="aurora"><img src="aurora/preview.gif" width="240" alt="aurora"></a><br><a href="aurora"><b>AURORA</b></a></td>
    <td align="center"><a href="chorrol"><img src="chorrol/preview.gif" width="240" alt="chorrol"></a><br><a href="chorrol"><b>CHORROL</b></a></td>
    <td align="center"><a href="knight"><img src="knight/preview.gif" width="240" alt="knight"></a><br><a href="knight"><b>KNIGHT</b></a></td>
  </tr>
  <tr>
    <td align="center"><a href="malenia"><img src="malenia/preview.gif" width="240" alt="malenia"></a><br><a href="malenia"><b>MALENIA</b></a></td>
    <td align="center"><a href="riverwood"><img src="riverwood/preview.gif" width="240" alt="riverwood"></a><br><a href="riverwood"><b>RIVERWOOD</b></a></td>
    <td align="center"><a href="seasons"><img src="seasons/preview.gif" width="240" alt="seasons"></a><br><a href="seasons"><b>SEASONS</b></a></td>
  </tr>
  <tr>
    <td align="center"><a href="whiterun"><img src="whiterun/preview.gif" width="240" alt="whiterun"></a><br><a href="whiterun"><b>WHITERUN</b></a></td>
  </tr>
</table>

### Usage
```sh
./pixel setup            # create .venv and install requirements (runs automatically on first use)
./pixel list             # list scenes
./pixel <scene>          # open a scene in a live window
./pixel render <scene>   # write <scene>/preview.mp4 and preview.gif (or: render all)
./pixel new <name>       # scaffold <name>/<name>.py from engine/template.py
```

A scene is any top-level folder with a script that defines `Renderer`, `FPS`, `LOOP` and an `if __name__ == "__main__":` entry point.
