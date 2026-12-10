import receipt_crop
import ocr
import summerizer_prompt

def main():
    receipt_crop.receipt_crop()
    ocr.run_ocr()
    summerizer_prompt.prompt()

if __name__ == "__main__":
    main()