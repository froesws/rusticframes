//! The one open Parquet file a read shares: its footer, positional reads
//! and the reader builders made from them.

use crate::error::RusticFramesError;
use crate::io::open_nonempty;
use arrow::datatypes::SchemaRef;
use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, Length};
use std::fs::File;
use std::io::{BufReader, Read};
use std::sync::Arc;

pub(super) type Builder = ParquetRecordBatchReaderBuilder<SharedFile>;

/// Files with fewer rows are decoded by one reader even with `rayon`.
/// Measured on `lineitem` (16 columns, generic x86-64): from 16,384 rows
/// one task per column reads 1.7-1.9x faster (whole file or the 7 columns
/// of TPC-H q1, 7 or 22 threads); at 4,096 rows q1 is a draw (0.1 ms), so
/// waking the pool and building a reader per column stops paying off.
#[cfg(feature = "rayon")]
pub(super) const PAR_MIN_ROWS: usize = 16_384;

// An open Parquet file and its footer, read once: readers are built from
// it instead of each reading the footer again. Clones share both.
#[derive(Clone)]
pub(super) struct ParquetFile {
    pub(super) file: SharedFile,
    pub(super) metadata: ArrowReaderMetadata,
}

impl ParquetFile {
    // The whole schema of the file, from its footer.
    pub(super) fn schema(&self) -> &SchemaRef {
        self.metadata.schema()
    }

    // A reader builder over the file, from the footer already read.
    fn builder(&self) -> Builder {
        Builder::new_with_metadata(self.file.clone(), self.metadata.clone())
    }

    // A reader of every row of the root columns at `indices` (every column
    // for `None`), in batches of the file's row count, so normally one.
    pub(super) fn reader(
        &self,
        indices: Option<&[usize]>,
    ) -> Result<ParquetRecordBatchReader, RusticFramesError> {
        let mut builder = self.builder();
        if let Some(indices) = indices {
            let mask = ProjectionMask::roots(builder.parquet_schema(), indices.iter().copied());
            builder = builder.with_projection(mask);
        }
        // Batch size equal to the total row count yields a single batch,
        // skipping the full data copy in concat_batches.
        let total_rows = builder.metadata().file_metadata().num_rows() as usize;
        Ok(builder.with_batch_size(total_rows.max(1)).build()?)
    }
}

// The one open file every reader of a read shares, read with positional
// reads: readers on other threads never move a shared cursor, and all of
// them read the file that was opened, even if `path` is replaced meanwhile.
// Reads, errors and lengths are those of `parquet`'s `ChunkReader` for a
// `File`.
#[derive(Clone)]
pub(super) struct SharedFile(Arc<File>);

impl Length for SharedFile {
    fn len(&self) -> u64 {
        Length::len(self.0.as_ref())
    }
}

impl ChunkReader for SharedFile {
    type T = BufReader<FileAt>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(BufReader::new(FileAt(Arc::clone(&self.0), start)))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let mut buffer = Vec::with_capacity(length);
        let read = FileAt(Arc::clone(&self.0), start)
            .take(length as u64)
            .read_to_end(&mut buffer)?;
        if read != length {
            return Err(ParquetError::EOF(format!(
                "Expected to read {length} bytes, read only {read}"
            )));
        }
        Ok(buffer.into())
    }
}

// A reader of a shared file from an offset of its own.
pub(super) struct FileAt(Arc<File>, u64);

impl Read for FileAt {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(self.0.as_ref(), buf, self.1)?;
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(self.0.as_ref(), buf, self.1)?;
        // Elsewhere through the shared cursor, so whole reads and
        // `ScanChunks::read` keep to one reader there.
        #[cfg(not(any(unix, windows)))]
        let read = {
            use std::io::{Seek, SeekFrom};
            let mut file = self.0.as_ref();
            file.seek(SeekFrom::Start(self.1))?;
            file.read(buf)?
        };
        self.1 += read as u64;
        Ok(read)
    }
}

// Opens `path` and reads its footer, rejecting empty files.
pub(super) fn open(path: &str) -> Result<ParquetFile, RusticFramesError> {
    let file = SharedFile(Arc::new(open_nonempty(path)?));
    // The options `ParquetRecordBatchReaderBuilder::try_new` uses.
    let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
        .map_err(|e| RusticFramesError::SchemaMismatch(e.to_string()))?;
    Ok(ParquetFile { file, metadata })
}
