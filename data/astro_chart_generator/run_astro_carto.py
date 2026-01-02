from astro_cartography.api import app

if __name__ == "__main__":
    print("Démarrage de l'Astrocartographie In Mundo...")
    print("Interface disponible sur http://localhost:5000")
    app.run(port=5000, debug=True)
