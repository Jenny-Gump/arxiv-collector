-- Add Yandex.Disk support fields to raw_images table
-- This migration adds cloud storage tracking for images

-- Add new columns to raw_images table
ALTER TABLE raw_images 
ADD COLUMN IF NOT EXISTS yandex_disk_url TEXT,
ADD COLUMN IF NOT EXISTS yandex_disk_path TEXT,
ADD COLUMN IF NOT EXISTS upload_status VARCHAR(20) DEFAULT 'pending',
ADD COLUMN IF NOT EXISTS upload_date TIMESTAMP,
ADD COLUMN IF NOT EXISTS last_sync_date TIMESTAMP;

-- Create index for upload status
CREATE INDEX IF NOT EXISTS idx_raw_images_upload_status 
ON raw_images(upload_status);

-- Create index for Yandex URLs 
CREATE INDEX IF NOT EXISTS idx_raw_images_yandex_url 
ON raw_images(yandex_disk_url);

-- Add comment to describe the columns
COMMENT ON COLUMN raw_images.yandex_disk_url IS 'Public URL for accessing the image on Yandex.Disk';
COMMENT ON COLUMN raw_images.yandex_disk_path IS 'Path to the image file on Yandex.Disk';
COMMENT ON COLUMN raw_images.upload_status IS 'Status of upload: pending, uploading, completed, failed';
COMMENT ON COLUMN raw_images.upload_date IS 'Timestamp when image was uploaded to Yandex.Disk';
COMMENT ON COLUMN raw_images.last_sync_date IS 'Last time the image was synced with Yandex.Disk';

-- Update existing records to have pending status
UPDATE raw_images 
SET upload_status = 'pending' 
WHERE upload_status IS NULL;