import sys
from PyQt5.QtWidgets import QApplication
from gui_app import HeartDiseasePredictor

def main():
    app = QApplication(sys.argv)
    window = HeartDiseasePredictor()
    window.show()
    sys.exit(app.exec_())
    

if __name__ == "__main__":
    main()
